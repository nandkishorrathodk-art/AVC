"""[6] run_live_agent.py: End-to-End Autonomous Local VLA Agent Runner.

Single-command entrypoint to launch the 100% offline Single-Brain Local VLA pipeline:
1. EyeStream (100 FPS Live Retina + ConvGRU Surprise Detector)
2. FoveaReader (High-acuity central pixel zoom; pixel-only, no OCR)
3. LiveNarrator (Local sensory commentary for state telemetry)
4. HandMotor (Biological Minimum-Jerk Mouse Servoing + Ripple Verifier)
5. LLMBridge (Local VLA Engine Bridge — zero external cloud LLM calls)
6. CognitivePlanner (Hierarchical Goal Decomposition & Multi-Step Reasoning)
7. WorkflowCoordinator (Cross-Application Context & Window Switching)
8. ObstacleRecoveryManager (Dynamic Recovery on Modals, Locks & Syntax Errors)

Usage:
    python run_live_agent.py --goal "Check screen and describe active window"
    python run_live_agent.py --monitor --seconds 10
"""
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import re
import sys
import time
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

# Ensure safe UTF-8 output on Windows consoles
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from .eye_stream import EyeStream, UI_CATEGORIES
from .fovea_reader import FovealElement, FoveaReader
from .hand_motor import HandMotor
from .llm_bridge import LLMBridge
from .narrator import LiveNarrator
from .cognitive import (
    ApplicationRole,
    CognitivePlanner,
    ObstacleRecoveryManager,
    ObstacleType,
    WorkflowCoordinator,
)
from avcs.control.capability import CapabilityKernel, GroundingEvidence, MUTATING_OPS as KERNEL_MUTATING_OPS

# Category tokens the eye stream actually emits. The scoring below used to test
# for "text_like"/"graphic", which no producer emits, so those branches were
# dead. Derive from the single vocabulary source so the two cannot drift.
TEXT_CATEGORIES = frozenset({"text_input"})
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
    eye: EyeStream,
    elements: List[FovealElement],
    coord: Optional[Tuple[float, float]],
    target_desc: Optional[str],
) -> Optional[Tuple[Tuple[int, int], Tuple[float, float], str]]:
    """Resolve canonical VLA coordinates or semantic foveal elements to screen pixels."""
    if coord is not None and len(coord) >= 2:
        cx, cy = float(coord[0]), float(coord[1])
        if 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0:
            norm_x, norm_y = cx, cy
        else:
            ref_w = float(max(1, getattr(eye.geometry, "virtual_width", 1920)))
            ref_h = float(max(1, getattr(eye.geometry, "virtual_height", 1080)))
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
            if motor.is_failsafe_tripped():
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
    hud = (
        f"Turn {turn} | act={action} | peak={peak_probability:.3f} | "
        f"kernel={badge} ({reason[:64]})"
    )
    draw.rectangle((0, 0, w, 28), fill=(15, 18, 24))
    draw.text((8, 6), hud, fill=(90, 245, 140) if allowed else (255, 110, 110))
    pil_img.save(out_path, format="PNG")
    return out_path


def _authorize_live_action(
    kernel: CapabilityKernel,
    *,
    op: str,
    query: Optional[str],
    source: str,
    peak_probability: float,
    point_norm: Optional[Tuple[float, float]],
    frame: Optional[object],
) -> Tuple[bool, str]:
    """Enforce fail-closed CapabilityKernel policy before any physical actuation."""
    # Heuristic fallback never carries calibrated neural grounding confidence.
    effective_peak = float(peak_probability) if source in ("local_vla", "llm") else 0.0
    evidence = GroundingEvidence(
        candidate_point_norm=point_norm,
        peak_probability=effective_peak,
        target_present=effective_peak >= kernel.min_peak_probability,
        authorized=(source in ("local_vla", "llm")),
        active_query=query,
    )
    decision = kernel.authorize(op=op, query=query, evidence=evidence, frame=frame)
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
) -> None:
    dpi_mode = ensure_windows_dpi_awareness()
    print("\n[AVCS Agent] Initializing Autonomous Live Agent...")
    print(f"[Objective]: {goal}")
    print(f"[DPI Awareness]: {dpi_mode}")
    if dry_run:
        print(f"[Safety Mode]: DRY-RUN active (Physical actuation bypassed; overlays -> {overlay_dir}). Corner breakout active.\n")
    else:
        print("[Safety Mode]: LIVE ACTUATION active (CapabilityKernel gated). Press ESC or move cursor to any corner to abort.\n")

    active_grants = (
        tuple(granted_ops)
        if granted_ops is not None
        else (tuple(KERNEL_MUTATING_OPS) if not dry_run else ())
    )
    capability_kernel = CapabilityKernel(
        granted_ops=active_grants if not dry_run else (),
        min_peak_probability=0.75,
    )
    preview_kernel = CapabilityKernel(
        granted_ops=tuple(KERNEL_MUTATING_OPS),
        min_peak_probability=0.75,
    )

    vla_engine = None
    backend_norm = (model_backend or "auto").strip().lower()
    if checkpoint_path or openvino_dir or backend_norm in ("gui_actor_3b", "openvino_3b"):
        from avcs.runtime.vla_engine import FastVLAInferenceEngine

        use_mock_weights = dry_run and not checkpoint_path and not openvino_dir
        if checkpoint_path:
            vla_engine = FastVLAInferenceEngine.from_checkpoint(
                checkpoint_path,
                dry_run=use_mock_weights,
                max_pixels=int(max_pixels),
                coord_strategy=coord_strategy or "subpixel",
                min_peak_probability=0.75,
                fail_closed_wait=False,
                model_backend=backend_norm,
                openvino_dir=openvino_dir,
                ov_device=ov_device,
            )
        else:
            vla_engine = FastVLAInferenceEngine(
                dry_run=use_mock_weights,
                max_pixels=int(max_pixels),
                coord_strategy=coord_strategy or "subpixel",
                min_peak_probability=0.75,
                fail_closed_wait=False,
                model_backend=backend_norm,
                openvino_dir=openvino_dir,
                ov_device=ov_device,
            )
        ov_note = f" | ov_device={vla_engine.ov_device}" if vla_engine.openvino_dir else ""
        print(
            f"[Single-Pass VLA] backend={vla_engine.model_backend} | coord={vla_engine.coord_strategy} "
            f"| max_pixels={vla_engine.max_pixels} | ckpt_loaded={vla_engine.checkpoint_loaded}{ov_note}"
        )

    eye = EyeStream()
    fovea = FoveaReader()
    narrator = LiveNarrator()
    motor = HandMotor()
    brain = LLMBridge(api_key=api_key, base_url=base_url, vla_engine=vla_engine)

    fixture_frame: Optional[np.ndarray] = None
    if fixture_image:
        with Image.open(fixture_image) as fim:
            fixture_frame = np.asarray(fim.convert("RGB"), dtype=np.uint8)
        eye.grab_screen = lambda: fixture_frame  # type: ignore[method-assign]

    # Prefrontal Cognitive Mission Operators
    planner = CognitivePlanner()
    workflow = WorkflowCoordinator()
    recovery_mgr = ObstacleRecoveryManager()

    plan_graph = planner.decompose_goal(goal)
    print(f"[Cognitive Planner] Goal decomposed into {len(plan_graph.steps)} steps:")
    print(plan_graph.to_summary_prompt())
    print()

    print(f"[AVCS Eye] Weights: {eye.weights_status}")
    if sys.platform != "win32":
        print("[Hand Motor] Non-Windows host: motor actuation is disabled (read-only perception).")

    last_action = None
    last_ripple = None

    for turn in range(1, max_turns + 1):
        tripped, trip_reason = is_kill_switch_pressed(motor)
        if tripped and not dry_run:
            print(f"[SAFETY] Hardware kill-switch triggered ({trip_reason}); halting live agent.")
            break
        print(f"--- [Turn {turn}/{max_turns}] ---")

        # Check if plan is already completed
        if planner.state.status == "completed" or plan_graph.is_complete():
            print("[AVCS Agent] All mission steps successfully completed!")
            break

        current_step = planner.get_next_step()
        step_desc = current_step.description if current_step else goal
        if current_step:
            print(f"[Active Plan Step {current_step.id}]: {current_step.description}")

        # 1. Retina Observation (<6ms)
        eye_frame = eye.step()
        active_window = ""

        # 2. Foveal Inspection of Interactive Elements
        elements = fovea.inspect(eye_frame.raw_frame, eye_frame.hotspots, max_inspect=5)
        fovea_patches = [e.patch for e in elements if e.patch is not None]

        # 3. Dynamic Obstacle Detection
        obstacle = recovery_mgr.detect_obstacle(
            surprise_score=eye_frame.surprise_score,
            has_popup=eye_frame.has_popup,
            ripple_verified=last_ripple.verified if last_ripple else None,
            is_stable=eye_frame.is_stable,
        )
        if obstacle:
            print(f"[Obstacle Alert]: {obstacle.description} (type={obstacle.obstacle_type.value}, surprise={obstacle.surprise_magnitude:.2f})")
            rec_directive = recovery_mgr.generate_recovery(obstacle)
            print(f"[Recovery Directive]: Action='{rec_directive.action}', Strategy='{rec_directive.strategy}', Reason='{rec_directive.reason}'")
            if rec_directive.action == "abort":
                print(f"[AVCS Agent] Aborting execution due to unresolvable obstacle: {rec_directive.reason}")
                planner.state.status = "failed"
                break
            planner.reformulate_plan(obstacle.description)

        # 4. Live Commentary (AVCS speaks to LLM)
        commentary = narrator.narrate(
            eye_frame=eye_frame,
            active_window="",
            foveal_elements=elements,
            ripple_verified=last_ripple.verified if last_ripple else None,
            prior_action=last_action,
        )

        if commentary:
            print(commentary.to_llm_prompt())
        else:
            print("[AVCS Live Eye]: Screen static, holding state.")

        # 5. Local VLA Directive (Single-Brain Local VLA Engine)
        if commentary:
            directive = brain.plan_next_step(
                step_desc,
                commentary,
                fovea_patches=fovea_patches,
                frame=eye_frame.raw_frame,
            )
            print(
                f"[Local VLA Order]: Action='{directive.action}', Target='{directive.target}', "
                f"Reason='{directive.reason}' (planner={directive.source})"
            )
            if directive.source not in ("local_vla", "llm"):
                print("[LLMBridge] No local VLA weights loaded; using offline heuristic planner.")

            act = directive.action.lower()
            peak_prob = float(getattr(directive, "confidence", 0.0))

            if act in ("finish", "stop", "abort"):
                print(f"[AVCS Agent] Task {act}: {directive.reason}")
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
                if act != "abort" and current_step:
                    planner.mark_step_complete(current_step.id, directive.reason)
                elif act == "abort":
                    planner.state.status = "failed"
                break

            if act == "wait":
                print("[AVCS Agent] Waiting for screen content to settle...")
                if dry_run:
                    save_dry_run_overlay_png(
                        eye_frame.raw_frame,
                        Path(overlay_dir) / f"turn_{turn:03d}_wait.png",
                        action="wait",
                        point_px=None,
                        peak_probability=peak_prob,
                        allowed=True,
                        reason="wait",
                        turn=turn,
                    )
                else:
                    time.sleep(1.0)
                if current_step and current_step.action_type == "wait":
                    planner.mark_step_complete(current_step.id, "wait completed")
                continue

            if act == "switch_app":
                target_role = directive.target or (current_step.app_role if current_step else "editor")
                switch_cmd = workflow.switch_window(target_role)
                print(f"[Workflow Coordinator] Switching application context to '{target_role}': {switch_cmd}")
                if current_step:
                    planner.mark_step_complete(current_step.id, f"switched to {target_role}")

            elif act in ("click", "left_click", "right_click", "double_click", "triple_click", "mouse_move"):
                resolved = _resolve_screen_point(eye, elements, directive.coordinate, directive.target)
                if resolved is not None:
                    (screen_x, screen_y), norm_pt, desc = resolved
                    print(f"[Hand Motor] {act} at ({screen_x}, {screen_y}) targeting {desc}...")

                    if not dry_run:
                        tripped, trip_reason = is_kill_switch_pressed(motor)
                        if tripped:
                            print(f"[SAFETY] Halted before {act}: {trip_reason}")
                            break
                        allowed, cap_reason = _authorize_live_action(
                            capability_kernel,
                            op=act,
                            query=directive.target or step_desc,
                            source=directive.source,
                            peak_probability=peak_prob,
                            point_norm=norm_pt,
                            frame=eye_frame.raw_frame,
                        )
                        if not allowed:
                            print(f"[CapabilityKernel] Refused {act}: {cap_reason}")
                            continue
                        pre_frame = eye_frame.raw_frame
                        try:
                            if act in ("click", "left_click"):
                                success = motor.click(screen_x, screen_y)
                            elif act == "right_click":
                                success = motor.right_click(screen_x, screen_y)
                            elif act == "double_click":
                                success = motor.double_click(screen_x, screen_y)
                            elif act == "triple_click":
                                success = motor.triple_click(screen_x, screen_y)
                            else:
                                success = motor.move_to(screen_x, screen_y)
                        except RuntimeError as exc:
                            print(f"[SAFETY] Motor movement halted by fail-safe: {exc}")
                            break
                        if success:
                            if act == "mouse_move":
                                last_action = f"moved to {desc}"
                                if current_step:
                                    planner.mark_step_complete(current_step.id, "mouse_move completed")
                            else:
                                last_ripple = motor.verify_ripple(eye.grab_screen, norm_pt, pre_frame)
                                last_action = f"{act} on {desc}"
                                print(f"[Ripple Verifier]: Verified={last_ripple.verified}, Energy={last_ripple.surprise_magnitude}")
                                if last_ripple.verified:
                                    recovery_mgr.record_outcome("unresponsive_target", True)
                                    if current_step:
                                        planner.mark_step_complete(current_step.id, f"{act} registered")
                                else:
                                    recovery_mgr.record_outcome("unresponsive_target", False)
                        else:
                            print("[WARNING] Motor movement halted by corner breakout failsafe.")
                            break
                    else:
                        prev_ok, prev_reason = _authorize_live_action(
                            preview_kernel,
                            op=act,
                            query=directive.target or step_desc,
                            source=directive.source,
                            peak_probability=peak_prob,
                            point_norm=norm_pt,
                            frame=eye_frame.raw_frame,
                        )
                        fh, fw = eye_frame.raw_frame.shape[:2]
                        ov_px = (int(round(norm_pt[0] * fw)), int(round(norm_pt[1] * fh)))
                        ov_file = save_dry_run_overlay_png(
                            eye_frame.raw_frame,
                            Path(overlay_dir) / f"turn_{turn:03d}_{act}.png",
                            action=act,
                            point_px=ov_px,
                            peak_probability=peak_prob,
                            allowed=prev_ok,
                            reason=prev_reason,
                            turn=turn,
                        )
                        print(
                            f"[DRY RUN] {act} preview={'ALLOW' if prev_ok else 'BLOCK'} ({prev_reason}) | "
                            f"overlay={ov_file} (physical actuation bypassed)."
                        )
                        if current_step:
                            planner.mark_step_complete(current_step.id, f"dry run {act}")

            elif act in ("left_click_drag", "drag", "drag_start"):
                if directive.end_coordinate is None:
                    print(f"[CapabilityKernel] Fail-closed NOOP for {act}: missing/untrained end_coordinate payload.")
                    if dry_run:
                        save_dry_run_overlay_png(
                            eye_frame.raw_frame,
                            Path(overlay_dir) / f"turn_{turn:03d}_{act}_noop.png",
                            action=act,
                            point_px=directive.coordinate,
                            peak_probability=peak_prob,
                            allowed=False,
                            reason="missing end_coordinate -> safe NOOP",
                            turn=turn,
                        )
                    continue
                start_res = _resolve_screen_point(
                    eye, elements, directive.start_coordinate or directive.coordinate, directive.target
                )
                end_res = _resolve_screen_point(eye, elements, directive.end_coordinate, directive.target)
                if start_res is not None and end_res is not None:
                    (sx, sy), _, start_desc = start_res
                    (ex, ey), end_norm, end_desc = end_res
                    print(f"[Hand Motor] Dragging from ({sx}, {sy}) [{start_desc}] to ({ex}, {ey}) [{end_desc}]...")
                    if not dry_run:
                        tripped, trip_reason = is_kill_switch_pressed(motor)
                        if tripped:
                            print(f"[SAFETY] Halted before drag: {trip_reason}")
                            break
                        allowed, cap_reason = _authorize_live_action(
                            capability_kernel,
                            op="drag",
                            query=directive.target or step_desc,
                            source=directive.source,
                            peak_probability=peak_prob,
                            point_norm=end_norm,
                            frame=eye_frame.raw_frame,
                        )
                        if not allowed:
                            print(f"[CapabilityKernel] Refused drag: {cap_reason}")
                            continue
                        pre_frame = eye_frame.raw_frame
                        try:
                            success = motor.drag(sx, sy, ex, ey)
                        except RuntimeError as exc:
                            print(f"[SAFETY] Drag halted by fail-safe: {exc}")
                            break
                        if success:
                            last_ripple = motor.verify_ripple(eye.grab_screen, end_norm, pre_frame)
                            last_action = f"dragged from ({sx},{sy}) to ({ex},{ey})"
                            if current_step:
                                planner.mark_step_complete(current_step.id, "drag completed")
                        else:
                            print("[WARNING] Drag halted by corner breakout failsafe.")
                            break
                    else:
                        print("[DRY RUN] Physical drag bypassed (pass --live to authorize physical drag).")
                        if current_step:
                            planner.mark_step_complete(current_step.id, "dry run drag")

            elif act == "scroll":
                if not directive.scroll_delta or directive.scroll_delta == (0, 0):
                    print("[CapabilityKernel] Fail-closed NOOP for scroll: missing/untrained scroll_delta payload.")
                    if dry_run:
                        save_dry_run_overlay_png(
                            eye_frame.raw_frame,
                            Path(overlay_dir) / f"turn_{turn:03d}_scroll_noop.png",
                            action="scroll",
                            point_px=directive.coordinate,
                            peak_probability=peak_prob,
                            allowed=False,
                            reason="missing/untrained scroll_delta -> safe NOOP",
                            turn=turn,
                        )
                    continue
                dx, dy = directive.scroll_delta
                delta = dy if dy != 0 else dx
                resolved = _resolve_screen_point(eye, elements, directive.coordinate, directive.target) if directive.coordinate else None
                sx, sy = resolved[0] if resolved is not None else (None, None)
                print(f"[Hand Motor] Scrolling wheel delta={delta}" + (f" at ({sx}, {sy})" if sx is not None else ""))
                if not dry_run:
                    tripped, trip_reason = is_kill_switch_pressed(motor)
                    if tripped:
                        print(f"[SAFETY] Halted before scroll: {trip_reason}")
                        break
                    allowed, cap_reason = _authorize_live_action(
                        capability_kernel,
                        op="scroll",
                        query=directive.target or step_desc,
                        source=directive.source,
                        peak_probability=peak_prob,
                        point_norm=None,
                        frame=eye_frame.raw_frame,
                    )
                    if not allowed:
                        print(f"[CapabilityKernel] Refused scroll: {cap_reason}")
                        continue
                    try:
                        success = motor.scroll(delta, x=sx, y=sy)
                        if success:
                            last_action = f"scrolled delta={delta}"
                    except RuntimeError as exc:
                        print(f"[SAFETY] Scroll halted by fail-safe: {exc}")
                        break
                else:
                    print("[DRY RUN] Physical scroll bypassed (pass --live to authorize scroll).")
                if current_step:
                    planner.mark_step_complete(current_step.id, f"scrolled delta={delta}")

            elif act in ("hotkey", "key"):
                keys = directive.keys or []
                if not keys:
                    print(f"[CapabilityKernel] Fail-closed NOOP for {act}: missing/untrained keys payload.")
                    if dry_run:
                        save_dry_run_overlay_png(
                            eye_frame.raw_frame,
                            Path(overlay_dir) / f"turn_{turn:03d}_{act}_noop.png",
                            action=act,
                            point_px=None,
                            peak_probability=peak_prob,
                            allowed=False,
                            reason="missing/untrained keys -> safe NOOP",
                            turn=turn,
                        )
                    continue
                print(f"[Hand Motor] Sending key/hotkey: {keys}")
                if not dry_run:
                    tripped, trip_reason = is_kill_switch_pressed(motor)
                    if tripped:
                        print(f"[SAFETY] Halted before {act}: {trip_reason}")
                        break
                    allowed, cap_reason = _authorize_live_action(
                        capability_kernel,
                        op="hotkey" if len(keys) > 1 else "press_key",
                        query="+".join(keys),
                        source=directive.source,
                        peak_probability=peak_prob,
                        point_norm=None,
                        frame=eye_frame.raw_frame,
                    )
                    if not allowed:
                        print(f"[CapabilityKernel] Refused {act}: {cap_reason}")
                        continue
                    try:
                        if len(keys) == 1:
                            motor.key(keys[0])
                        else:
                            motor.hotkey(*keys)
                        last_action = f"hotkey {'+'.join(keys)}"
                    except RuntimeError as exc:
                        print(f"[SAFETY] Key injection halted by fail-safe: {exc}")
                        break
                else:
                    print("[DRY RUN] Physical hotkey bypassed (pass --live to authorize real keystrokes).")
                if current_step:
                    planner.mark_step_complete(current_step.id, f"hotkey {'+'.join(keys)}")

            elif act in ("type", "type_text"):
                if not directive.text:
                    print(f"[CapabilityKernel] Fail-closed NOOP for {act}: missing/untrained text payload.")
                    if dry_run:
                        save_dry_run_overlay_png(
                            eye_frame.raw_frame,
                            Path(overlay_dir) / f"turn_{turn:03d}_{act}_noop.png",
                            action=act,
                            point_px=None,
                            peak_probability=peak_prob,
                            allowed=False,
                            reason="missing/untrained text -> safe NOOP",
                            turn=turn,
                        )
                    continue
                print(f"[Hand Motor] Typing text: '{directive.text}'")
                if not dry_run:
                    tripped, trip_reason = is_kill_switch_pressed(motor)
                    if tripped:
                        print(f"[SAFETY] Halted before type_text: {trip_reason}")
                        break
                    allowed, cap_reason = _authorize_live_action(
                        capability_kernel,
                        op="type_text",
                        query=directive.target or step_desc,
                        source=directive.source,
                        peak_probability=peak_prob,
                        point_norm=None,
                        frame=eye_frame.raw_frame,
                    )
                    if not allowed:
                        print(f"[CapabilityKernel] Refused type_text: {cap_reason}")
                        continue
                    try:
                        motor.type_text(directive.text)
                        last_action = f"typed '{directive.text}'"
                    except RuntimeError as exc:
                        print(f"[SAFETY] Keyboard typing halted by fail-safe: {exc}")
                        break
                else:
                    print("[DRY RUN] Physical keyboard typing bypassed (pass --live to authorize real keystrokes).")
                if current_step:
                    planner.mark_step_complete(current_step.id, f"typed '{directive.text}'")

        time.sleep(0.5)

    eye.close()


def run_monitor(seconds: int = 10, api_key: Optional[str] = None) -> None:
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


def run_check(api_key: Optional[str] = None) -> int:
    print("[AVCS Diagnostic Health Check]")
    print("Version: 0.2.0")
    print(f"Host OS: {sys.platform}")

    # 1. System 1 EyeStream & Retina
    weights_loaded = False
    try:
        eye = EyeStream()
        frame = eye.step()
        print(f"[*] System 1 Retina: OK ({frame.raw_frame.shape[1]}x{frame.raw_frame.shape[0]} px, latency={frame.latency_ms:.2f}ms)")
        weights_loaded = bool(eye.weights_loaded)
        if weights_loaded:
            print(f"[*] Model Weights: OK ({eye.weights_status})")
        else:
            print(f"[!] Model Weights: NOT LOADED ({eye.weights_status})")
        eye.close()
    except Exception as e:
        print(f"[!] System 1 Retina: FAILED ({e})")
        return 1

    # 2. Fovea Reader
    try:
        reader = FoveaReader()
        print(f"[*] Fovea Reader (Pure-Pixel): OK (crop_size={reader.crop_size}px)")
    except Exception as e:
        print(f"[!] Fovea Reader: FAILED ({e})")
        return 1

    # 3. Hand Motor & Win32
    try:
        motor = HandMotor()
        screen_w, screen_h = motor.get_screen_size()
        print(f"[*] Hand Motor & Desktop Geometry: OK (Screen: {screen_w}x{screen_h}, Pure-Pixel Mode)")
    except Exception as e:
        print(f"[!] Hand Motor: FAILED ({e})")
        return 1

    # 4. Cognitive Planner
    try:
        planner = CognitivePlanner()
        plan = planner.decompose_goal("Inspect test report")
        print(f"[*] Cognitive Planner: OK (Generated {len(plan.steps)} plan steps)")
    except Exception as e:
        print(f"[!] Cognitive Planner: FAILED ({e})")
        return 1

    # 5. Local VLA Bridge
    try:
        bridge = LLMBridge()
        print(f"[*] Local VLA Bridge: OK (Endpoint: {bridge.base_url}, Model: {bridge.model_name}, Mode: 100% offline local VLA)")
    except Exception as e:
        print(f"[!] Local VLA Bridge: FAILED ({e})")
        return 1

    if not weights_loaded:
        print(
            "\n[CHECKS INCOMPLETE] Plumbing is wired, but no trained checkpoint was "
            "loaded, so perception is untrained. This is not a passing perception "
            "check. See 'Model Weights' above."
        )
        return 2

    print("\n[ALL CHECKS PASSED] AVCS is operational with a loaded checkpoint.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="AVCS Autonomous Live Agent Runner")
    parser.add_argument("--version", action="version", version="AVCS-SDK v0.2.0 (Parth Labs)")
    parser.add_argument("--check", action="store_true", help="Run system diagnostic health check")
    parser.add_argument("--goal", type=str, default="Inspect screen and summarize active window state", help="Goal for the agent")
    parser.add_argument("--monitor", action="store_true", help="Run live commentary monitor")
    parser.add_argument("--seconds", type=int, default=8, help="Duration for monitor mode")
    parser.add_argument("--dry-run", action="store_true", help="Bypass physical mouse clicks and keyboard typing (simulation mode; default)")
    parser.add_argument("--live", action="store_true", help="Authorize live physical Win32 mouse clicks and keyboard typing (default: disabled)")
    parser.add_argument("--api-key", type=str, default=None, help="Authentication key for encrypted .avcs model vault")
    parser.add_argument("--base-url", type=str, default=None, help="Custom LLM API Base URL")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained single-pass VLA checkpoint (.pt)")
    parser.add_argument("--model-backend", type=str, default="auto", choices=["auto", "gui_actor_3b", "openvino_3b", "custom"], help="Local VLA model backend")
    parser.add_argument("--openvino-dir", type=str, default=None, help="Path to exported OpenVINO IR directory (embed_tokens/visual/language_model)")
    parser.add_argument("--ov-device", type=str, default="CPU", choices=["CPU", "GPU", "NPU", "AUTO"], help="OpenVINO target execution device")
    parser.add_argument("--max-pixels", type=int, default=560 * 896, help="Max visual pixels for single-pass Qwen processor (e.g. 501760 or 1003520)")
    parser.add_argument("--coord-strategy", type=str, default=None, choices=["subpixel", "sharpened", "soft"], help="Coordinate decoding head (default: subpixel for gui_actor_3b)")
    parser.add_argument("--max-turns", type=int, default=10, help="Maximum agent perception-action turns")
    parser.add_argument("--overlay-dir", type=str, default="runs/live_dry_run_overlays", help="Directory to write dry-run crosshair preview PNGs")
    parser.add_argument("--fixture-image", type=str, default=None, help="Optional static screenshot PNG path for repeatable dry-run verification")
    args = parser.parse_args()

    ensure_windows_dpi_awareness()
    if args.api_key:
        os.environ["AVCS_API_KEY"] = args.api_key

    if args.check:
        sys.exit(run_check(api_key=args.api_key))
    elif args.monitor:
        run_monitor(args.seconds, api_key=args.api_key)
    else:
        is_dry_run = bool(args.dry_run or not args.live)
        run_agent(
            args.goal,
            max_turns=args.max_turns,
            dry_run=is_dry_run,
            api_key=args.api_key,
            base_url=args.base_url,
            checkpoint_path=args.checkpoint,
            model_backend=args.model_backend,
            max_pixels=args.max_pixels,
            coord_strategy=args.coord_strategy,
            overlay_dir=args.overlay_dir,
            fixture_image=args.fixture_image,
            openvino_dir=args.openvino_dir,
            ov_device=args.ov_device,
        )


if __name__ == "__main__":
    main()

