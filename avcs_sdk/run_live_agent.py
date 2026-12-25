"""Pure-RGB single-brain local VLA desktop agent.

The active control path is one capture -> one local VLA forward pass ->
capability-gated motor action. It does not instantiate the legacy cortex,
foveal reader, narrator, goal planner, workflow coordinator, or recovery
manager. ``--monitor`` and ``--check`` remain separate legacy diagnostics.

Usage:
    python run_live_agent.py --goal "Check screen and describe active window"
    python run_live_agent.py --monitor --seconds 10
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

# Ensure safe UTF-8 output on Windows consoles
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from .rgb_capture import PureRGBFrameCapture, RGBFrame
from .hand_motor import HandMotor
from .local_vla_bridge import LocalVLABridge
from avcs.control.capability import CapabilityKernel, GroundingEvidence, MUTATING_OPS as KERNEL_MUTATING_OPS

if TYPE_CHECKING:
    from .fovea_reader import FovealElement

# Category tokens the eye stream actually emits. The scoring below used to test
# for "text_like"/"graphic", which no producer emits, so those branches were
# dead. Derive from the single vocabulary source so the two cannot drift.
TEXT_CATEGORIES = frozenset({"text_input"})
UI_CATEGORIES = frozenset({"interactive_control", "text_input", "toggle_icon", "modal_dialog", "content_region"})
INTERACTIVE_CATEGORIES = UI_CATEGORIES - TEXT_CATEGORIES - {"content_region"}


def resolve_semantic_target(
    target_query: Optional[str],
    elements: List[FovealElement],
) -> Optional[FovealElement]:
    """Semantically resolve the best matching FovealElement for a cognitive directive.

    Matches query keywords against element categories, visual texture metrics
    (glyphs, edges, contrast), and spatial quadrants without hardcoded coordinates.
    """
    if not elements:
        return None
    if not target_query:
        return elements[0]

    q_lower = target_query.lower()

    def score_element(elem: FovealElement) -> float:
        score = 0.0
        # 1. Category matching
        if elem.category.lower() in q_lower:
            score += 3.0

        # 2. Text / code / syntax matching. Dense, high-contrast detail is the
        # pixel evidence for glyph-like content; both metrics come from the
        # foveal crop, not from a phantom attribute.
        if any(w in q_lower for w in ("code", "syntax", "text", "line", "type", "script")):
            if elem.category in TEXT_CATEGORIES:
                score += 3.0
            score += elem.edge_density * 0.15
            score += elem.contrast * 0.05

        # 3. Interactive controls / buttons / dialogs
        if any(w in q_lower for w in ("button", "dismiss", "ok", "cancel", "close", "dialog", "click", "control")):
            if elem.category in INTERACTIVE_CATEGORIES:
                score += 3.0
            score += elem.contrast * 0.05

        # 4. Spatial quadrant matching
        cx, cy = elem.center_norm
        if "top" in q_lower and cy < 0.35:
            score += 2.0
        if "bottom" in q_lower and cy > 0.65:
            score += 2.0
        if "left" in q_lower and cx < 0.35:
            score += 2.0
        if "right" in q_lower and cx > 0.65:
            score += 2.0
        if "center" in q_lower and (0.25 <= cx <= 0.75 and 0.25 <= cy <= 0.75):
            score += 2.0

        # 5. Base detection confidence
        score += float(elem.confidence)
        return score

    scored = [(score_element(e), e) for e in elements]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[0][1]


def _resolve_screen_point(
    eye: PureRGBFrameCapture,
    elements: List[FovealElement],
    coord: Optional[Tuple[float, float]],
    target_desc: Optional[str],
    frame_size: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[Tuple[int, int], Tuple[float, float], str]]:
    """Resolve canonical VLA coordinates or semantic foveal elements to screen pixels."""
    if coord is not None and len(coord) >= 2:
        raw_x, raw_y = coord[0], coord[1]
        cx, cy = float(raw_x), float(raw_y)
        is_explicit_float = (
            isinstance(raw_x, float) and isinstance(raw_y, float)
            and 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0
        )
        if is_explicit_float:
            norm_x, norm_y = cx, cy
        else:
            if frame_size is not None and frame_size[0] > 0 and frame_size[1] > 0:
                ref_w, ref_h = float(frame_size[0]), float(frame_size[1])
            else:
                ref_w = float(max(1, getattr(eye.geometry, "width", 1920)))
                ref_h = float(max(1, getattr(eye.geometry, "height", 1080)))
            norm_x = max(0.0, min(1.0, cx / ref_w))
            norm_y = max(0.0, min(1.0, cy / ref_h))
        sx, sy = eye.geometry.to_screen(norm_x, norm_y)
        return (sx, sy), (norm_x, norm_y), f"vla_coord at ({norm_x:.2f}, {norm_y:.2f})"

    if elements:
        target_elem = resolve_semantic_target(target_desc, elements) or elements[0]
        sx, sy = eye.geometry.to_screen(target_elem.center_norm[0], target_elem.center_norm[1])
        return (sx, sy), target_elem.center_norm, target_elem.describe()

    return None


_DPI_CONTEXT_APPLIED = False


def ensure_windows_dpi_awareness() -> str:
    """Enforce Win32 PER_MONITOR_AWARE_V2 (-4) so normalized [0, 1] points match 150% DPI pixels with 0.0 px drift."""
    global _DPI_CONTEXT_APPLIED
    if sys.platform != "win32":
        return "non_win32"
    if _DPI_CONTEXT_APPLIED:
        return "PER_MONITOR_AWARE_V2"
    try:
        user32 = ctypes.windll.user32
        if hasattr(user32, "SetProcessDpiAwarenessContext"):
            if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
                _DPI_CONTEXT_APPLIED = True
                return "PER_MONITOR_AWARE_V2"
    except Exception:
        pass
    try:
        shcore = ctypes.windll.shcore
        if shcore.SetProcessDpiAwareness(2) == 0:
            _DPI_CONTEXT_APPLIED = True
            return "PROCESS_PER_MONITOR_DPI_AWARE"
    except Exception:
        pass
    try:
        if ctypes.windll.user32.SetProcessDPIAware():
            _DPI_CONTEXT_APPLIED = True
            return "PROCESS_DPI_AWARE"
    except Exception:
        pass
    return "unavailable"


def is_kill_switch_pressed(motor: Optional[HandMotor] = None) -> Tuple[bool, str]:
    """Check both Escape key hardware emergency kill-switch and 4-corner cursor breakout failsafe."""
    if motor is not None:
        try:
            if bool(motor.is_failsafe_tripped):
                return True, "corner_breakout_failsafe"
        except Exception:
            pass
    if sys.platform == "win32":
        try:
            state = int(ctypes.windll.user32.GetAsyncKeyState(0x1B))
            if state & 0x8000:
                return True, "esc_key_kill_switch"
        except Exception:
            pass
    return False, ""


def save_dry_run_overlay_png(
    frame: np.ndarray,
    out_path: Path,
    *,
    action: str,
    point_px: Optional[Tuple[int, int]],
    peak_probability: float,
    allowed: bool,
    reason: str,
    turn: int,
    requested_allowed: Optional[bool] = None,
) -> Path:
    """Render predicted crosshair + action + CapabilityKernel decision overlay PNG for safe dry-run review."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(frame)
    if arr.ndim == 2:
        pil_img = Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")
    elif arr.shape[-1] == 4:
        pil_img = Image.fromarray(arr[:, :, :3].astype(np.uint8), mode="RGB")
    else:
        pil_img = Image.fromarray(arr[:, :, :3].astype(np.uint8), mode="RGB")

    draw = ImageDraw.Draw(pil_img)
    w, h = pil_img.size
    if point_px is not None:
        px = max(0, min(w - 1, int(point_px[0])))
        py = max(0, min(h - 1, int(point_px[1])))
        r = 14
        draw.ellipse((px - r, py - r, px + r, py + r), outline=(255, 48, 48), width=3)
        draw.line((px - r - 6, py, px + r + 6, py), fill=(255, 48, 48), width=2)
        draw.line((px, py - r - 6, px, py + r + 6), fill=(255, 48, 48), width=2)
        draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(255, 255, 0))

    badge = "ALLOW" if allowed else "BLOCK"
    req_suffix = ""
    if requested_allowed is not None:
        req_suffix = f" | req={'ALLOW' if requested_allowed else 'BLOCK'}"
    hud = (
        f"Turn {turn} | act={action} | peak={peak_probability:.3f} | "
        f"all={badge}{req_suffix} ({reason[:52]})"
    )
    draw.rectangle((0, 0, w, 28), fill=(15, 18, 24))
    hud_ok = allowed and (requested_allowed is not False)
    draw.text((8, 6), hud, fill=(90, 245, 140) if hud_ok else (255, 110, 110))
    pil_img.save(out_path, format="PNG")
    return out_path


def _preview_action_auth(
    preview_kernel: CapabilityKernel,
    requested_preview_kernel: CapabilityKernel,
    *,
    op: str,
    query: Optional[str],
    source: str,
    peak_probability: float,
    point_norm: Optional[Tuple[float, float]],
    frame: Optional[object],
    arguments: Optional[Dict[str, Any]] = None,
    label: Optional[str] = None,
) -> Tuple[bool, str, bool, str]:
    """Evaluate dry-run authorization against both all-mutating-ops and actual requested --grant sets."""
    all_allowed, all_reason = _authorize_live_action(
        preview_kernel,
        op=op,
        query=query,
        source=source,
        peak_probability=peak_probability,
        point_norm=point_norm,
        frame=frame,
        arguments=arguments,
    )
    req_allowed, req_reason = _authorize_live_action(
        requested_preview_kernel,
        op=op,
        query=query,
        source=source,
        peak_probability=peak_probability,
        point_norm=point_norm,
        frame=frame,
        arguments=arguments,
    )
    display = label or op
    print(
        f"[DRY RUN] {display} preview_all={'ALLOW' if all_allowed else 'BLOCK'} ({all_reason}) | "
        f"preview_requested={'ALLOW' if req_allowed else 'BLOCK'} ({req_reason}); physical actuation bypassed."
    )
    return all_allowed, all_reason, req_allowed, req_reason


def _authorize_live_action(
    kernel: CapabilityKernel,
    *,
    op: str,
    query: Optional[str],
    source: str,
    peak_probability: float,
    point_norm: Optional[Tuple[float, float]],
    frame: Optional[object],
    arguments: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str]:
    """Enforce fail-closed CapabilityKernel policy before any physical actuation."""
    # Heuristic fallback never carries calibrated neural grounding confidence.
    try:
        raw_peak = float(peak_probability)
    except (TypeError, ValueError, OverflowError):
        raw_peak = float("nan")
    effective_peak = raw_peak if source in ("local_vla", "llm") else 0.0
    if op in ("hotkey", "press_key", "type_text", "scroll"):
        if not math.isfinite(effective_peak):
            return False, f"non-point op '{op}' confidence is non-finite"
        if effective_peak < kernel.min_peak_probability:
            return (
                False,
                f"non-point op '{op}' confidence {effective_peak:.3f} below floor {kernel.min_peak_probability:.2f}",
            )
    evidence = GroundingEvidence(
        candidate_point_norm=point_norm,
        peak_probability=effective_peak,
        target_present=effective_peak >= kernel.min_peak_probability,
        authorized=(source in ("local_vla", "llm")),
        active_query=query,
    )
    decision = kernel.authorize(op=op, query=query, evidence=evidence, frame=frame, arguments=arguments)
    return bool(decision.allowed), str(decision.reason)


def run_agent(
    goal: str,
    max_turns: int = 10,
    dry_run: bool = True,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    granted_ops: Optional[List[str]] = None,
    checkpoint_path: Optional[str] = None,
    model_backend: str = "auto",
    max_pixels: int = 560 * 896,
    coord_strategy: Optional[str] = None,
    overlay_dir: str = "runs/live_dry_run_overlays",
    fixture_image: Optional[str] = None,
    openvino_dir: Optional[str] = None,
    ov_device: str = "CPU",
    session_id: Optional[str] = None,
    continuous_video: bool = False,
    capture_fps: float = 30.0,
    stream_fps: float = 8.0,
    max_action_age_ms: float = 500.0,
    stream_report: Optional[Path] = None,
    stream_codec: str = "h264rgb",
    max_verify_retries: int = 1,
    max_unverified_streak: int = 3,
) -> None:
    """Run the sovereign single-brain Pure-RGB frame/action loop.

    No goal decomposition, foveal classifier, narrator, heuristic planner, or
    external service participates in this active control path. A missing trained
    checkpoint produces WAIT. Motor actions remain capability-gated.

    ``continuous_video`` is available only with a private remote WebSocket VLA;
    it streams fresh frames while that same single-frame policy is inferring.
    """
    if fixture_image and not dry_run:
        raise ValueError("--fixture-image is restricted to --dry-run; live actuation requires a fresh desktop capture")
    if stream_report is not None and (not continuous_video or not base_url or checkpoint_path):
        raise ValueError("--stream-report requires the remote continuous video path")
    if stream_report is not None and stream_report.exists():
        raise FileExistsError(f"Stream report already exists: {stream_report}")
    if continuous_video and not all(
        math.isfinite(float(rate)) and float(rate) > 0
        for rate in (capture_fps, stream_fps, max_action_age_ms)
    ):
        raise ValueError("continuous video rates and max_action_age_ms must be finite and positive")

    dpi_mode = ensure_windows_dpi_awareness()
    print("\n[AVCS Agent] Initializing Single-Brain VLA Agent...")
    print(f"[Objective]: {goal}")
    print(f"[DPI Awareness]: {dpi_mode}")
    if dry_run:
        print(f"[Safety Mode]: DRY-RUN active (Physical actuation bypassed; overlays -> {overlay_dir}). Corner breakout active.\n")
    else:
        print("[Safety Mode]: LIVE ACTUATION active (CapabilityKernel gated). Press ESC or move cursor to any corner to abort.\n")

    if granted_ops is None:
        active_grants: Tuple[str, ...] = ()
    elif any(str(g).strip().lower() == "all" for g in granted_ops):
        active_grants = tuple(KERNEL_MUTATING_OPS)
    else:
        active_grants = tuple(str(g).strip().lower() for g in granted_ops if str(g).strip())
    capability_kernel = CapabilityKernel(
        granted_ops=active_grants if not dry_run else (),
        min_peak_probability=0.75,
    )
    preview_kernel = CapabilityKernel(
        granted_ops=tuple(KERNEL_MUTATING_OPS),
        min_peak_probability=0.75,
    )
    requested_preview_kernel = CapabilityKernel(
        granted_ops=active_grants,
        min_peak_probability=0.75,
    )
    if dry_run:
        grant_label = ", ".join(active_grants) if active_grants else "none"
        print(f"[Dry-Run Requested Grants]: {grant_label} (all-mutating-ops preview also shown)")
    if max_verify_retries < 0:
        raise ValueError("max_verify_retries must be >= 0")
    if max_unverified_streak < 1:
        raise ValueError("max_unverified_streak must be >= 1")

    vla_engine = None
    remote_vla_client = None
    cleaned_base_url = base_url.strip() if isinstance(base_url, str) and base_url.strip() else None
    eff_session_id = session_id.strip() if isinstance(session_id, str) and session_id.strip() else None
    if checkpoint_path:
        from avcs.runtime.vla_engine import FastVLAInferenceEngine

        vla_engine = FastVLAInferenceEngine.from_checkpoint(
            checkpoint_path,
            dry_run=False,
            max_pixels=int(max_pixels),
            coord_strategy=coord_strategy or "subpixel",
            min_peak_probability=0.75,
            fail_closed_wait=True,
            model_backend=model_backend,
            openvino_dir=openvino_dir,
            ov_device=ov_device,
        )
        ov_note = f" | ov_device={vla_engine.ov_device}" if vla_engine.openvino_dir else ""
        print(
            f"[Single-Pass VLA] backend={vla_engine.model_backend} | coord={vla_engine.coord_strategy} "
            f"| max_pixels={vla_engine.max_pixels} | ckpt_loaded={vla_engine.checkpoint_loaded}{ov_note}"
        )
    elif cleaned_base_url:
        import uuid
        from avcs.runtime.vla_client import VLAClient

        if not eff_session_id:
            eff_session_id = f"live-{uuid.uuid4().hex[:12]}"
        remote_vla_client = VLAClient(
            server_url=cleaned_base_url,
            api_key=api_key,
            session_id=eff_session_id,
        )
        print(f"[Single-Pass VLA] backend=remote_vla | endpoint={cleaned_base_url} | session_id={eff_session_id}")
    else:
        print("[Single-Brain VLA] No trained checkpoint supplied; model actions are disabled and WAIT is enforced.")

    fixture_frame: Optional[np.ndarray] = None
    if fixture_image:
        with Image.open(fixture_image) as fim:
            fixture_frame = np.asarray(fim.convert("RGB"), dtype=np.uint8)

    eye = PureRGBFrameCapture(fixture_frame=fixture_frame)
    motor = HandMotor()
    if remote_vla_client is not None:
        brain = LocalVLABridge(
            base_url=cleaned_base_url,
            remote_vla_client=remote_vla_client,
            allow_private_vla_server=True,
        )
    else:
        # Active in-process actuation never uses remote credentials or endpoints.
        brain = LocalVLABridge(vla_engine=vla_engine, in_process_only=True)
    if sys.platform != "win32":
        print("[Hand Motor] Non-Windows host: motor actuation is disabled (read-only perception).")

    remote_frame_stream = None
    report_context: Dict[str, Any] = {}
    terminal_proposal = None
    run_started = time.monotonic()
    try:
        if continuous_video:
            if remote_vla_client is None:
                raise ValueError("--continuous-video currently requires --base-url for a private WebSocket VLA server")
            remote_frame_stream = remote_vla_client.start_video_stream(
                eye.grab_screen,
                goal,
                capture_fps=capture_fps,
                stream_fps=stream_fps,
                max_action_age_ms=max_action_age_ms,
                track_motor_context=True,
                sync_actions=True,
                stream_codec=stream_codec,
            )
            print(
                f"[Continuous Pure-RGB Video] codec={stream_codec}, capture={capture_fps:g} FPS, "
                f"send<= {stream_fps:g} FPS, stale-action cutoff={max_action_age_ms:g} ms"
            )
        last_motor_completion = 0.0
        consecutive_unverified = 0

        def record_motor_completion(result, action, cursor_xy=None) -> None:
            nonlocal last_motor_completion
            if remote_frame_stream is not None:
                last_motor_completion = remote_frame_stream.record_motor_completion(result["seq"], action, cursor_xy)

        def stream_result_is_current(result) -> bool:
            if result is None:
                return True
            captured_at = float(result["capture_monotonic"])
            if captured_at <= last_motor_completion:
                print(f"[Continuous Pure-RGB Video] Dropped seq={result['seq']} captured before the last action completed.")
                return False
            age_ms = (time.monotonic() - captured_at) * 1000.0
            if not math.isfinite(age_ms) or not 0 <= age_ms <= max_action_age_ms:
                print(f"[Continuous Pure-RGB Video] Dropped stale seq={result['seq']} ({age_ms:.1f} ms).")
                return False
            return True

        if remote_frame_stream is not None and not dry_run:
            def guard_pointer_dispatch() -> bool:
                return (
                    stream_result is not None and remote_frame_stream.error is None
                    and not is_kill_switch_pressed(motor)[0]
                    and stream_result_is_current(stream_result)
                )
            motor.stream_guard = guard_pointer_dispatch

        for turn in range(1, max_turns + 1):
            tripped, trip_reason = is_kill_switch_pressed(motor)
            if tripped and not dry_run:
                print(f"[SAFETY] Hardware kill-switch triggered ({trip_reason}); halting live agent.")
                break

            print(f"--- [Turn {turn}/{max_turns}] ---")
            stream_result = None
            if remote_frame_stream is not None:
                while stream_result is None:
                    try:
                        stream_result = remote_frame_stream.next_result(timeout=0.25)
                    except TimeoutError:
                        tripped, trip_reason = is_kill_switch_pressed(motor)
                        if tripped and not dry_run:
                            print(f"[SAFETY] Hardware kill-switch triggered while waiting for stream result ({trip_reason}); halting live agent.")
                            break
                if stream_result is None:
                    break
                response = stream_result["response"]
                if stream_report is not None:
                    for key in ("model_backend", "checkpoint_loaded", "checkpoint_sha256", "max_pixels"):
                        if key in response:
                            report_context[key] = response[key]
                if response.get("error"):
                    raise RuntimeError(f"Continuous VLA server error: {response['error']}")
                frame_age_ms = max(
                    0.0,
                    (time.monotonic() - float(stream_result["capture_monotonic"])) * 1000.0,
                )
                remote_frame_stream.record_action_freshness(frame_age_ms)
                if not stream_result_is_current(stream_result) or stream_result["frame"] is None:
                    continue
                eye_frame = RGBFrame(stream_result["frame"], 0.0)
                directive = brain._command_from_vla_dict(response, goal)
            else:
                eye_frame = eye.step()
                directive = brain.act_from_rgb(goal, eye_frame.raw_frame)
            act = directive.action.lower()
            peak_prob = float(getattr(directive, "confidence", 0.0))
            print(
                f"[Single-Brain VLA] Action='{act}', Target='{directive.target}', "
                f"Reason='{directive.reason}', peak={peak_prob:.3f}"
            )

            if act in ("finish", "stop", "abort"):
                terminal_proposal = act
                if dry_run:
                    save_dry_run_overlay_png(
                        eye_frame.raw_frame,
                        Path(overlay_dir) / f"turn_{turn:03d}_{act}.png",
                        action=act,
                        point_px=None,
                        peak_probability=peak_prob,
                        allowed=True,
                        reason=directive.reason or act,
                        turn=turn,
                    )
                print(f"[AVCS Agent] Task {act}: {directive.reason}")
                break

            if act == "wait":
                if dry_run:
                    save_dry_run_overlay_png(
                        eye_frame.raw_frame,
                        Path(overlay_dir) / f"turn_{turn:03d}_wait.png",
                        action=act,
                        point_px=None,
                        peak_probability=peak_prob,
                        allowed=True,
                        reason=directive.reason or "wait",
                        turn=turn,
                    )
                elif remote_frame_stream is None:
                    time.sleep(1.0)
                if directive.failure:
                    print(f"[AVCS Agent] Halting after fail-closed WAIT: {directive.reason}")
                    break
                continue

            if act == "switch_app":
                print("[CapabilityKernel] Fail-closed NOOP: switch_app is not a trained single-pass action.")
                continue

            fh_raw, fw_raw = eye_frame.raw_frame.shape[:2]
            frame_sz = (int(fw_raw), int(fh_raw))

            if act in ("click", "left_click", "right_click", "double_click", "triple_click", "mouse_move"):
                resolved = _resolve_screen_point(eye, [], directive.coordinate, directive.target, frame_size=frame_sz)
                if resolved is None:
                    point = None
                    norm_point = None
                    desc = "missing VLA coordinate"
                else:
                    point, norm_point, desc = resolved
                if point is None or norm_point is None:
                    if dry_run:
                        save_dry_run_overlay_png(
                            eye_frame.raw_frame,
                            Path(overlay_dir) / f"turn_{turn:03d}_{act}_noop.png",
                            action=act,
                            point_px=None,
                            peak_probability=peak_prob,
                            allowed=False,
                            reason=desc,
                            turn=turn,
                        )
                    print(f"[CapabilityKernel] Fail-closed NOOP for {act}: {desc}.")
                    continue

                sx, sy = point
                if dry_run:
                    allowed, reason, req_allowed, _ = _preview_action_auth(
                        preview_kernel,
                        requested_preview_kernel,
                        op=act,
                        query=directive.target or goal,
                        source=directive.source,
                        peak_probability=peak_prob,
                        point_norm=norm_point,
                        frame=eye_frame.raw_frame,
                        label=act,
                    )
                    h, w = eye_frame.raw_frame.shape[:2]
                    save_dry_run_overlay_png(
                        eye_frame.raw_frame,
                        Path(overlay_dir) / f"turn_{turn:03d}_{act}.png",
                        action=act,
                        point_px=(int(round(norm_point[0] * w)), int(round(norm_point[1] * h))),
                        peak_probability=peak_prob,
                        allowed=allowed,
                        requested_allowed=req_allowed,
                        reason=reason,
                        turn=turn,
                    )
                    continue

                tripped, trip_reason = is_kill_switch_pressed(motor)
                if tripped:
                    print(f"[SAFETY] Halted before {act}: {trip_reason}")
                    break
                allowed, reason = _authorize_live_action(
                    capability_kernel,
                    op=act,
                    query=directive.target or goal,
                    source=directive.source,
                    peak_probability=peak_prob,
                    point_norm=norm_point,
                    frame=eye_frame.raw_frame,
                )
                if not allowed:
                    print(f"[CapabilityKernel] Refused {act}: {reason}")
                    continue
                before = eye_frame.raw_frame
                if not stream_result_is_current(stream_result):
                    continue
                try:
                    if act in ("click", "left_click"):
                        success = motor.click(sx, sy)
                    elif act == "right_click":
                        success = motor.right_click(sx, sy)
                    elif act == "double_click":
                        success = motor.double_click(sx, sy)
                    elif act == "triple_click":
                        success = motor.triple_click(sx, sy)
                    else:
                        success = motor.move_to(sx, sy)
                except RuntimeError as exc:
                    print(f"[SAFETY] Motor movement halted by fail-safe: {exc}")
                    break
                if not success:
                    print("[WARNING] Motor movement did not complete. Halting.")
                    break
                # Triple-click has no embedding in the ten-action checkpoint.
                action_name = {"click": "left_click", "triple_click": None}.get(act, act)
                record_motor_completion(stream_result, action_name, norm_point)
                if act == "mouse_move":
                    continue
                result = motor.verify_ripple(eye.grab_screen, norm_point, before)
                verified = bool(result.verified)
                print(f"[Ripple Verifier]: Verified={verified}, Energy={result.surprise_magnitude:.3f}")
                if not verified:
                    if remote_frame_stream is None:
                        time.sleep(0.15)
                    recheck = motor.verify_ripple(eye.grab_screen, norm_point, before, timeout_ms=200.0)
                    verified = bool(recheck.verified)
                    if verified:
                        print(
                            f"[Ripple Verifier][settle-recheck]: Verified=True, "
                            f"Energy={recheck.surprise_magnitude:.3f}"
                        )
                    elif (
                        max_verify_retries > 0
                        and act != "triple_click"
                        and remote_frame_stream is None
                        and not is_kill_switch_pressed(motor)[0]
                    ):
                        retry_allowed, retry_reason = _authorize_live_action(
                            capability_kernel,
                            op=act,
                            query=directive.target or goal,
                            source=directive.source,
                            peak_probability=peak_prob,
                            point_norm=norm_point,
                            frame=eye_frame.raw_frame,
                        )
                        if retry_allowed:
                            print(f"[RECOVERY] Click unverified; retrying {act} once at ({sx}, {sy}).")
                            retry_before = eye.grab_screen()
                            try:
                                if act in ("click", "left_click"):
                                    retry_ok = motor.click(sx, sy)
                                elif act == "right_click":
                                    retry_ok = motor.right_click(sx, sy)
                                else:
                                    retry_ok = motor.double_click(sx, sy)
                            except RuntimeError as exc:
                                print(f"[SAFETY] Retry halted by fail-safe: {exc}")
                                break
                            if not retry_ok:
                                print("[WARNING] Retry motor movement did not complete. Halting.")
                                break
                            retry_result = motor.verify_ripple(eye.grab_screen, norm_point, retry_before)
                            verified = bool(retry_result.verified)
                            print(
                                f"[Ripple Verifier][retry]: Verified={verified}, "
                                f"Energy={retry_result.surprise_magnitude:.3f}"
                            )
                        else:
                            print(f"[RECOVERY] Retry skipped; capability refused ({retry_reason}).")
                if verified:
                    consecutive_unverified = 0
                else:
                    consecutive_unverified += 1
                    print(
                        f"[RECOVERY] Action {act} remained unverified "
                        f"({consecutive_unverified}/{max_unverified_streak})."
                    )
                    if consecutive_unverified >= max_unverified_streak:
                        print(
                            f"[RECOVERY] Halting after {consecutive_unverified} "
                            "consecutive unverified actions."
                        )
                        break
                continue

            if act in ("left_click_drag", "drag", "drag_start"):
                start_res = _resolve_screen_point(eye, [], directive.start_coordinate or directive.coordinate, directive.target, frame_size=frame_sz)
                end_res = _resolve_screen_point(eye, [], directive.end_coordinate, directive.target, frame_size=frame_sz)
                if start_res is None or end_res is None:
                    reason = "missing VLA drag endpoint"
                    if dry_run:
                        save_dry_run_overlay_png(
                            eye_frame.raw_frame,
                            Path(overlay_dir) / f"turn_{turn:03d}_{act}_noop.png",
                            action=act,
                            point_px=directive.coordinate,
                            peak_probability=peak_prob,
                            allowed=False,
                            reason=reason,
                            turn=turn,
                        )
                    print(f"[CapabilityKernel] Fail-closed NOOP for {act}: {reason}.")
                    continue
                (sx, sy), _, _ = start_res
                (ex, ey), _, end_desc = end_res
                start_norm = start_res[1]
                end_norm = end_res[1]
                drag_args = {"point2": end_norm, "peak2": peak_prob}
                if dry_run:
                    allowed, reason, req_allowed, _ = _preview_action_auth(
                        preview_kernel,
                        requested_preview_kernel,
                        op="drag",
                        query=directive.target or goal,
                        source=directive.source,
                        peak_probability=peak_prob,
                        point_norm=start_norm,
                        frame=eye_frame.raw_frame,
                        arguments=drag_args,
                        label=act,
                    )
                    h, w = eye_frame.raw_frame.shape[:2]
                    save_dry_run_overlay_png(
                        eye_frame.raw_frame,
                        Path(overlay_dir) / f"turn_{turn:03d}_{act}.png",
                        action=act,
                        point_px=(int(round(end_norm[0] * w)), int(round(end_norm[1] * h))),
                        peak_probability=peak_prob,
                        allowed=allowed,
                        requested_allowed=req_allowed,
                        reason=reason,
                        turn=turn,
                    )
                    continue
                tripped, trip_reason = is_kill_switch_pressed(motor)
                if tripped:
                    print(f"[SAFETY] Halted before drag: {trip_reason}")
                    break
                allowed, reason = _authorize_live_action(
                    capability_kernel, op="drag", query=directive.target or goal,
                    source=directive.source, peak_probability=peak_prob,
                    point_norm=start_norm, frame=eye_frame.raw_frame,
                    arguments=drag_args,
                )
                if not allowed:
                    print(f"[CapabilityKernel] Refused drag: {reason}")
                    continue
                before = eye_frame.raw_frame
                if not stream_result_is_current(stream_result):
                    continue
                try:
                    success = motor.drag(sx, sy, ex, ey)
                except RuntimeError as exc:
                    print(f"[SAFETY] Drag halted by fail-safe: {exc}")
                    break
                if success:
                    record_motor_completion(stream_result, "drag_start", end_norm)
                    end_result = motor.verify_ripple(eye.grab_screen, end_norm, before)
                    drag_verified = bool(end_result.verified)
                    start_energy = 0.0
                    if not drag_verified:
                        start_result = motor.verify_ripple(
                            eye.grab_screen, start_norm, before, timeout_ms=150.0
                        )
                        drag_verified = bool(start_result.verified)
                        start_energy = float(start_result.surprise_magnitude)
                    print(
                        f"[Ripple Verifier][drag]: Verified={drag_verified}, "
                        f"EndEnergy={end_result.surprise_magnitude:.3f}, StartEnergy={start_energy:.3f}"
                    )
                    if drag_verified:
                        consecutive_unverified = 0
                    else:
                        consecutive_unverified += 1
                        print(
                            f"[RECOVERY] Drag remained unverified "
                            f"({consecutive_unverified}/{max_unverified_streak}); not blindly re-dragging."
                        )
                        if consecutive_unverified >= max_unverified_streak:
                            print(
                                f"[RECOVERY] Halting after {consecutive_unverified} "
                                "consecutive unverified actions."
                            )
                            break
                else:
                    print("[WARNING] Drag halted by corner breakout failsafe.")
                    break
                continue

            if act == "scroll":
                if not directive.scroll_delta or directive.scroll_delta == (0, 0):
                    reason = "missing/untrained scroll_delta"
                    if dry_run:
                        save_dry_run_overlay_png(
                            eye_frame.raw_frame,
                            Path(overlay_dir) / f"turn_{turn:03d}_scroll_noop.png",
                            action=act,
                            point_px=None,
                            peak_probability=peak_prob,
                            allowed=False,
                            reason=reason,
                            turn=turn,
                        )
                    print(f"[CapabilityKernel] Fail-closed NOOP for scroll: {reason}.")
                    continue
                dx, dy = int(directive.scroll_delta[0]), int(directive.scroll_delta[1])
                resolved = _resolve_screen_point(eye, [], directive.coordinate, directive.target, frame_size=frame_sz) if directive.coordinate else None
                sx, sy = resolved[0] if resolved is not None else (None, None)
                scroll_args = {"scroll_delta": directive.scroll_delta}
                if dry_run:
                    allowed, reason, req_allowed, _ = _preview_action_auth(
                        preview_kernel,
                        requested_preview_kernel,
                        op="scroll",
                        query=directive.target or goal,
                        source=directive.source,
                        peak_probability=peak_prob,
                        point_norm=None,
                        frame=eye_frame.raw_frame,
                        arguments=scroll_args,
                        label=f"scroll(dx={dx}, dy={dy})",
                    )
                    save_dry_run_overlay_png(
                        eye_frame.raw_frame,
                        Path(overlay_dir) / f"turn_{turn:03d}_scroll.png",
                        action=act, point_px=(sx, sy) if sx is not None else None,
                        peak_probability=peak_prob, allowed=allowed,
                        requested_allowed=req_allowed,
                        reason=reason, turn=turn,
                    )
                    continue
                tripped, trip_reason = is_kill_switch_pressed(motor)
                if tripped:
                    print(f"[SAFETY] Halted before scroll: {trip_reason}")
                    break
                allowed, reason = _authorize_live_action(
                    capability_kernel, op="scroll", query=directive.target or goal,
                    source=directive.source, peak_probability=peak_prob,
                    point_norm=None, frame=eye_frame.raw_frame,
                    arguments=scroll_args,
                )
                if not allowed:
                    print(f"[CapabilityKernel] Refused scroll: {reason}")
                    continue
                if not stream_result_is_current(stream_result):
                    continue
                try:
                    if dy != 0 and dx != 0:
                        scroll_ok = motor.scroll(dy, x=sx, y=sy, horizontal_delta=dx)
                    elif dy != 0:
                        scroll_ok = motor.scroll(dy, x=sx, y=sy)
                    else:
                        scroll_ok = motor.hscroll(dx, x=sx, y=sy)
                    if not scroll_ok:
                        print("[Hand Motor] Scroll did not complete. Halting.")
                        break
                    record_motor_completion(stream_result, "scroll", resolved[1] if resolved is not None else None)
                except RuntimeError as exc:
                    print(f"[SAFETY] Scroll halted by fail-safe: {exc}")
                    break
                continue

            if act in ("hotkey", "key"):
                keys = directive.keys or []
                if not keys:
                    reason = "missing/untrained keys payload"
                    if dry_run:
                        save_dry_run_overlay_png(
                            eye_frame.raw_frame,
                            Path(overlay_dir) / f"turn_{turn:03d}_hotkey_noop.png",
                            action=act, point_px=None, peak_probability=peak_prob,
                            allowed=False, reason=reason, turn=turn,
                        )
                    print(f"[CapabilityKernel] Fail-closed NOOP for hotkey: {reason}.")
                    continue
                key_args = {"keys": keys}
                if dry_run:
                    op_name = "hotkey" if len(keys) > 1 else "press_key"
                    allowed, reason, req_allowed, _ = _preview_action_auth(
                        preview_kernel,
                        requested_preview_kernel,
                        op=op_name,
                        query="+".join(keys),
                        source=directive.source,
                        peak_probability=peak_prob,
                        point_norm=None,
                        frame=eye_frame.raw_frame,
                        arguments=key_args,
                        label=op_name,
                    )
                    save_dry_run_overlay_png(
                        eye_frame.raw_frame,
                        Path(overlay_dir) / f"turn_{turn:03d}_hotkey.png",
                        action=act, point_px=None, peak_probability=peak_prob,
                        allowed=allowed, requested_allowed=req_allowed,
                        reason=reason, turn=turn,
                    )
                    continue
                tripped, trip_reason = is_kill_switch_pressed(motor)
                if tripped:
                    print(f"[SAFETY] Halted before hotkey: {trip_reason}")
                    break
                allowed, reason = _authorize_live_action(
                    capability_kernel, op="hotkey" if len(keys) > 1 else "press_key",
                    query="+".join(keys), source=directive.source,
                    peak_probability=peak_prob, point_norm=None,
                    frame=eye_frame.raw_frame,
                    arguments=key_args,
                )
                if not allowed:
                    print(f"[CapabilityKernel] Refused hotkey: {reason}")
                    continue
                if not stream_result_is_current(stream_result):
                    continue
                try:
                    success = motor.hotkey(*keys) if len(keys) > 1 else motor.key(keys[0])
                    if not success:
                        print("[Hand Motor] Key injection did not complete. Halting.")
                        break
                    record_motor_completion(stream_result, "hotkey")
                except RuntimeError as exc:
                    print(f"[SAFETY] Keyboard injection halted by fail-safe: {exc}")
                    break
                continue

            if act in ("type", "type_text"):
                if not directive.text:
                    reason = "missing/untrained text payload"
                    if dry_run:
                        save_dry_run_overlay_png(
                            eye_frame.raw_frame,
                            Path(overlay_dir) / f"turn_{turn:03d}_type_noop.png",
                            action=act, point_px=None, peak_probability=peak_prob,
                            allowed=False, reason=reason, turn=turn,
                        )
                    print(f"[CapabilityKernel] Fail-closed NOOP for type_text: {reason}.")
                    continue
                type_args = {"text": directive.text}
                if dry_run:
                    allowed, reason, req_allowed, _ = _preview_action_auth(
                        preview_kernel,
                        requested_preview_kernel,
                        op="type_text",
                        query=directive.target or goal,
                        source=directive.source,
                        peak_probability=peak_prob,
                        point_norm=None,
                        frame=eye_frame.raw_frame,
                        arguments=type_args,
                        label="type_text",
                    )
                    save_dry_run_overlay_png(
                        eye_frame.raw_frame,
                        Path(overlay_dir) / f"turn_{turn:03d}_type.png",
                        action=act, point_px=None, peak_probability=peak_prob,
                        allowed=allowed, requested_allowed=req_allowed,
                        reason=reason, turn=turn,
                    )
                    continue
                tripped, trip_reason = is_kill_switch_pressed(motor)
                if tripped:
                    print(f"[SAFETY] Halted before type_text: {trip_reason}")
                    break
                allowed, reason = _authorize_live_action(
                    capability_kernel, op="type_text", query=directive.target or goal,
                    source=directive.source, peak_probability=peak_prob,
                    point_norm=None, frame=eye_frame.raw_frame,
                    arguments=type_args,
                )
                if not allowed:
                    print(f"[CapabilityKernel] Refused type_text: {reason}")
                    continue
                if not stream_result_is_current(stream_result):
                    continue
                try:
                    if not motor.type_text(directive.text):
                        print("[Hand Motor] Text injection did not complete. Halting.")
                        break
                    record_motor_completion(stream_result, "type_text")
                except RuntimeError as exc:
                    print(f"[SAFETY] Keyboard typing halted by fail-safe: {exc}")
                    break
                continue

            print(f"[CapabilityKernel] Fail-closed NOOP: unsupported action '{act}'.")
    finally:
        failed = sys.exc_info()[0] is not None
        elapsed_ms = round((time.monotonic() - run_started) * 1000.0, 2)
        if remote_frame_stream is not None:
            remote_frame_stream.stop()
            stats = remote_frame_stream.stats
            print(
                "[Continuous Pure-RGB Video] "
                f"captured={stats['frames_captured']}, sent={stats['frames_sent']}, "
                f"coalesced={stats['frames_coalesced_before_send']}, "
                f"matched={stats['responses_matched']}, unmatched={stats['responses_unmatched']}, "
                f"pre_action_drops={stats['responses_before_motor_completion']}, "
                f"result_coalesced={stats['results_coalesced_before_consume']}, "
                f"fresh={stats['predictions_fresh_at_decision']}, stale={stats['predictions_stale_at_decision']}, "
                f"frame_age_p50/p95_ms={stats['frame_age_p50_ms']}/{stats['frame_age_p95_ms']}, "
                f"completed={stats['actions_completed']}, skipped={stats['proposals_skipped']}, "
                f"server_skipped={stats['server_skipped_during_action']}, "
                f"capture_to_completion_p50/p95_ms={stats['capture_to_completion_p50_ms']}/"
                f"{stats['capture_to_completion_p95_ms']}"
            )
        eye.close()
        if stream_report is not None:
            stream_report.parent.mkdir(parents=True, exist_ok=True)
            report = {
                "schema_version": 1,
                "session_id": eff_session_id,
                "dry_run": dry_run,
                "capture_source": "fixture" if fixture_image is not None else "desktop",
                "capture_fps_requested": capture_fps,
                "stream_fps_requested": stream_fps,
                "stream_codec": stream_codec,
                "max_action_age_ms": max_action_age_ms,
                "elapsed_ms": elapsed_ms,
                "frame_age_boundary": "decoded_result_before_local_authorization",
                "terminal_proposal": terminal_proposal,
                "execution_error": failed,
                "task_outcome": "unverified",
                "model": report_context,
                "stream": stats if remote_frame_stream is not None else None,
            }
            with stream_report.open("x", encoding="utf-8") as destination:
                json.dump(report, destination, indent=2, allow_nan=False)
                destination.write("\n")

def run_monitor(seconds: int = 10, api_key: Optional[str] = None) -> None:
    from .eye_stream import EyeStream
    from .fovea_reader import FoveaReader
    from .narrator import LiveNarrator

    print(f"\n[AVCS Monitor] Streaming live screen commentary for {seconds} seconds...")
    eye = EyeStream()
    fovea = FoveaReader()
    narrator = LiveNarrator()
    motor = HandMotor()

    print(f"[AVCS Eye] Weights: {eye.weights_status}")

    t_end = time.time() + seconds
    while time.time() < t_end:
        eye_frame = eye.step()
        elements = fovea.inspect(eye_frame.raw_frame, eye_frame.hotspots, max_inspect=4)
        comm = narrator.narrate(eye_frame, "", elements)

        if comm:
            print(f"[{time.strftime('%H:%M:%S')}] {comm.narrative} | Latency: {eye_frame.latency_ms}ms")
        time.sleep(0.8)

    eye.close()


def run_vla_check(
    checkpoint_path: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model_backend: str = "auto",
    max_pixels: int = 560 * 896,
    coord_strategy: Optional[str] = None,
    openvino_dir: Optional[str] = None,
    ov_device: str = "CPU",
    load_model: bool = False,
) -> int:
    """Dedicated health check for the active 3B Pure-RGB VLA path (remote server or local checkpoint)."""
    import hashlib
    import urllib.error
    import urllib.request
    from avcs.runtime.vla_client import VLAClient

    print("[AVCS Active 3B VLA Health Check]")
    cleaned_url = base_url.strip() if isinstance(base_url, str) and base_url.strip() else None
    if not checkpoint_path and not cleaned_url:
        print("[!] Active 3B VLA: NOT CONFIGURED (pass --checkpoint <path.pt> or --base-url <url>).")
        return 2

    if cleaned_url:
        client = VLAClient(server_url=cleaned_url, api_key=api_key)
        base = client._strip_endpoint_suffixes(cleaned_url)
        if base.startswith("ws://"):
            base = "http://" + base[5:]
        elif base.startswith("wss://"):
            base = "https://" + base[6:]
        elif not (base.startswith("http://") or base.startswith("https://")):
            base = "http://" + base
        health_url = f"{base}/health"
        req = urllib.request.Request(health_url, headers=client._auth_headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                status_code = int(getattr(resp, "status", 200))
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            print(f"[!] Remote VLA /health ({health_url}): FAILED ({exc})")
            return 1
        has_weights = bool(payload.get("has_weights") or payload.get("checkpoint_loaded"))
        is_dry = bool(payload.get("dry_run"))
        print(
            f"[*] Remote VLA /health: HTTP {status_code} | status={payload.get('status')} "
            f"| backend={payload.get('model_backend')} | device={payload.get('device')} "
            f"| checkpoint_loaded={payload.get('checkpoint_loaded')} | max_pixels={payload.get('max_pixels')} "
            f"| sha256={str(payload.get('checkpoint_sha256') or '')[:12] or 'none'} | dry_run={payload.get('dry_run')}"
        )
        if status_code != 200 or payload.get("status") != "healthy":
            return 1
        if not has_weights or is_dry:
            print("[!] Remote VLA reachable but not serving trained non-dry-run weights.")
            return 2
        return 0

    ckpt = Path(str(checkpoint_path))
    if not ckpt.is_file():
        print(f"[!] Active 3B VLA Checkpoint: NOT FOUND ({ckpt})")
        return 1
    try:
        digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        import torch

        try:
            raw_obj = torch.load(str(ckpt), map_location="cpu", weights_only=True)
            load_mode = "weights_only"
        except Exception:
            raw_obj = torch.load(str(ckpt), map_location="cpu", weights_only=False)
            load_mode = "legacy_pickle"
    except Exception as exc:
        print(f"[!] Active 3B VLA Checkpoint: UNREADABLE ({exc})")
        return 1

    if isinstance(raw_obj, dict) and isinstance(raw_obj.get("model_state_dict"), dict):
        state = raw_obj["model_state_dict"]
        meta = raw_obj.get("run_metadata") if isinstance(raw_obj.get("run_metadata"), dict) else {}
        backend = raw_obj.get("model_backend") or meta.get("model_backend") or model_backend
        subpixel = raw_obj.get("subpixel_offset_weights_loaded")
        print(
            f"[*] Active 3B VLA Checkpoint: OK ({ckpt.name}, tensors={len(state)}, "
            f"backend={backend}, subpixel_loaded={subpixel}, sha256={digest[:12]}, load={load_mode})"
        )
    elif isinstance(raw_obj, dict):
        print(
            f"[*] Active 3B VLA Checkpoint: OK ({ckpt.name}, keys={len(raw_obj)}, "
            f"sha256={digest[:12]}, load={load_mode})"
        )
    else:
        print(f"[!] Active 3B VLA Checkpoint: UNEXPECTED FORMAT ({type(raw_obj).__name__})")
        return 1

    if load_model:
        try:
            from avcs.runtime.vla_engine import FastVLAInferenceEngine

            eng = FastVLAInferenceEngine.from_checkpoint(
                str(ckpt),
                dry_run=False,
                max_pixels=int(max_pixels),
                coord_strategy=coord_strategy or "subpixel",
                min_peak_probability=0.75,
                fail_closed_wait=True,
                model_backend=model_backend,
                openvino_dir=openvino_dir,
                ov_device=ov_device,
            )
            print(
                f"[*] Active 3B VLA Engine Load: OK (backend={eng.model_backend}, "
                f"ckpt_loaded={eng.checkpoint_loaded}, max_pixels={eng.max_pixels})"
            )
            if not eng.checkpoint_loaded:
                return 2
        except Exception as exc:
            print(f"[!] Active 3B VLA Engine Load: FAILED ({exc})")
            return 1
    return 0


def run_check(
    api_key: Optional[str] = None,
    *,
    checkpoint_path: Optional[str] = None,
    base_url: Optional[str] = None,
    model_backend: str = "auto",
    max_pixels: int = 560 * 896,
    coord_strategy: Optional[str] = None,
    openvino_dir: Optional[str] = None,
    ov_device: str = "CPU",
    load_model: bool = False,
) -> int:
    from .cognitive import CognitivePlanner
    from .eye_stream import EyeStream
    from .fovea_reader import FoveaReader

    print("[AVCS Diagnostic Health Check]")
    print("Version: 0.2.0")
    print(f"Host OS: {sys.platform}")

    # 1. [Legacy] System 1 EyeStream & Retina
    weights_loaded = False
    try:
        eye = EyeStream()
        frame = eye.step()
        print(f"[*] [legacy] System 1 Retina: OK ({frame.raw_frame.shape[1]}x{frame.raw_frame.shape[0]} px, latency={frame.latency_ms:.2f}ms)")
        weights_loaded = bool(eye.weights_loaded)
        if weights_loaded:
            print(f"[*] [legacy] Model Weights: OK ({eye.weights_status})")
        else:
            print(f"[!] [legacy] Model Weights: NOT LOADED ({eye.weights_status})")
        eye.close()
    except Exception as e:
        print(f"[!] [legacy] System 1 Retina: FAILED ({e})")
        return 1

    # 2. [Legacy] Fovea Reader
    try:
        reader = FoveaReader()
        print(f"[*] [legacy] Fovea Reader (Pure-Pixel): OK (crop_size={reader.crop_size}px)")
    except Exception as e:
        print(f"[!] [legacy] Fovea Reader: FAILED ({e})")
        return 1

    # 3. Hand Motor & Win32
    try:
        motor = HandMotor()
        screen_w, screen_h = motor.get_screen_size()
        print(f"[*] Hand Motor & Desktop Geometry: OK (Screen: {screen_w}x{screen_h}, Pure-Pixel Mode)")
    except Exception as e:
        print(f"[!] Hand Motor: FAILED ({e})")
        return 1

    # 4. [Legacy] Cognitive Planner
    try:
        planner = CognitivePlanner()
        plan = planner.decompose_goal("Inspect test report")
        print(f"[*] [legacy] Cognitive Planner: OK (Generated {len(plan.steps)} plan steps)")
    except Exception as e:
        print(f"[!] [legacy] Cognitive Planner: FAILED ({e})")
        return 1

    # 5. Local VLA Bridge
    try:
        bridge = LocalVLABridge()
        print(f"[*] Local VLA Bridge: OK (Endpoint: {bridge.base_url}, Model: {bridge.model_name}, Mode: 100% offline local VLA)")
    except Exception as e:
        print(f"[!] Local VLA Bridge: FAILED ({e})")
        return 1

    # 6. Active 3B VLA (separate from legacy System 1 modules above)
    vla_rc = run_vla_check(
        checkpoint_path=checkpoint_path,
        base_url=base_url,
        api_key=api_key,
        model_backend=model_backend,
        max_pixels=max_pixels,
        coord_strategy=coord_strategy,
        openvino_dir=openvino_dir,
        ov_device=ov_device,
        load_model=load_model,
    )
    if vla_rc == 1:
        return 1

    if not weights_loaded or vla_rc != 0:
        print(
            "\n[CHECKS INCOMPLETE] Plumbing is wired, but legacy perception or active "
            "3B VLA checkpoint/endpoint is not ready. See diagnostics above."
        )
        return 2

    print("\n[ALL CHECKS PASSED] AVCS is operational with loaded legacy and active 3B VLA checks.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure-RGB single-brain local VLA desktop agent")
    parser.add_argument("--version", action="version", version="AVCS-SDK v0.2.0 (Parth Labs)")
    parser.add_argument("--check", action="store_true", help="Run legacy + active 3B VLA diagnostic health check")
    parser.add_argument("--check-vla", action="store_true", help="Run dedicated active 3B VLA health check only")
    parser.add_argument("--load-vla", action="store_true", help="With --check/--check-vla, instantiate FastVLAInferenceEngine to verify loading")
    parser.add_argument("--goal", type=str, default="Inspect screen and summarize active window state", help="Goal for the agent")
    parser.add_argument("--monitor", action="store_true", help="Run live commentary monitor")
    parser.add_argument("--seconds", type=int, default=8, help="Duration for monitor mode")
    parser.add_argument("--dry-run", action="store_true", help="Bypass physical mouse clicks and keyboard typing (simulation mode; default)")
    parser.add_argument("--live", action="store_true", help="Authorize live physical Win32 mouse clicks and keyboard typing (default: disabled)")
    parser.add_argument("--grant", nargs="*", default=None, help="Explicit CapabilityKernel ops to authorize in --live mode (e.g. --grant click type_text, or --grant all)")
    parser.add_argument("--api-key", type=str, default=None, help="Authentication key for encrypted .avcs model vault")
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Private/tunneled Option A GPU server URL (e.g. http://127.0.0.1:8000 via Vast.ai SSH tunnel)",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained single-pass VLA checkpoint (.pt)")
    parser.add_argument("--model-backend", type=str, default="auto", choices=["auto", "gui_actor_3b", "openvino_3b", "custom"], help="Local VLA model backend")
    parser.add_argument("--openvino-dir", type=str, default=None, help="Path to exported OpenVINO IR directory (embed_tokens/visual/language_model)")
    parser.add_argument("--ov-device", type=str, default="CPU", choices=["CPU", "GPU", "NPU", "AUTO"], help="OpenVINO target execution device")
    parser.add_argument("--max-pixels", type=int, default=560 * 896, help="Max visual pixels for single-pass Qwen processor (e.g. 501760 or 1003520)")
    parser.add_argument("--coord-strategy", type=str, default=None, choices=["subpixel", "sharpened", "soft"], help="Coordinate decoding head (default: subpixel for gui_actor_3b)")
    parser.add_argument("--max-turns", type=int, default=10, help="Maximum agent perception-action turns")
    parser.add_argument("--overlay-dir", type=str, default="runs/live_dry_run_overlays", help="Directory to write dry-run crosshair preview PNGs")
    parser.add_argument("--fixture-image", type=str, default=None, help="Optional static screenshot PNG path for repeatable dry-run verification")
    parser.add_argument("--continuous-video", action="store_true", help="Enable continuous RGB frame streaming (also the default when --base-url is set)")
    parser.add_argument("--screenshot-loop", action="store_true", help="Use the legacy one-frame/one-action loop with --base-url")
    parser.add_argument("--capture-fps", type=float, default=30.0, help="Desktop capture rate for --continuous-video")
    parser.add_argument("--stream-fps", type=float, default=8.0, help="Maximum RGB frame send rate for --continuous-video")
    parser.add_argument(
        "--stream-codec",
        type=str,
        default="h264rgb",
        choices=["h264rgb", "h264", "jpeg"],
        help="Continuous video transport codec (default: h264rgb 4:4:4 over /ws/stream; jpeg keeps legacy /ws/act)",
    )
    parser.add_argument("--max-action-age-ms", type=float, default=500.0, help="Fail-closed freshness limit for a streamed frame prediction")
    parser.add_argument("--stream-report", type=Path, default=None,
                        help="Save local continuous-stream timing and terminal proposal as JSON")
    args = parser.parse_args()
    if args.continuous_video and args.screenshot_loop:
        parser.error("--continuous-video and --screenshot-loop are mutually exclusive")

    ensure_windows_dpi_awareness()
    if args.check_vla:
        if args.api_key:
            os.environ["AVCS_API_KEY"] = args.api_key
        sys.exit(
            run_vla_check(
                checkpoint_path=args.checkpoint,
                base_url=args.base_url,
                api_key=args.api_key,
                model_backend=args.model_backend,
                max_pixels=args.max_pixels,
                coord_strategy=args.coord_strategy,
                openvino_dir=args.openvino_dir,
                ov_device=args.ov_device,
                load_model=args.load_vla,
            )
        )
    elif args.check:
        if args.api_key:
            os.environ["AVCS_API_KEY"] = args.api_key
        sys.exit(
            run_check(
                api_key=args.api_key,
                checkpoint_path=args.checkpoint,
                base_url=args.base_url,
                model_backend=args.model_backend,
                max_pixels=args.max_pixels,
                coord_strategy=args.coord_strategy,
                openvino_dir=args.openvino_dir,
                ov_device=args.ov_device,
                load_model=args.load_vla,
            )
        )
    elif args.monitor:
        if args.api_key:
            os.environ["AVCS_API_KEY"] = args.api_key
        run_monitor(args.seconds, api_key=args.api_key)
    else:
        is_dry_run = bool(args.dry_run or not args.live)
        run_agent(
            args.goal,
            max_turns=args.max_turns,
            dry_run=is_dry_run,
            api_key=args.api_key,
            base_url=args.base_url,
            granted_ops=args.grant,
            checkpoint_path=args.checkpoint,
            model_backend=args.model_backend,
            max_pixels=args.max_pixels,
            coord_strategy=args.coord_strategy,
            overlay_dir=args.overlay_dir,
            fixture_image=args.fixture_image,
            openvino_dir=args.openvino_dir,
            ov_device=args.ov_device,
            continuous_video=bool(
                args.continuous_video
                or (args.base_url and not args.checkpoint and not args.screenshot_loop)
            ),
            capture_fps=args.capture_fps,
            stream_fps=args.stream_fps,
            max_action_age_ms=args.max_action_age_ms,
            stream_report=args.stream_report,
            stream_codec=args.stream_codec,
        )


if __name__ == "__main__":
    main()

