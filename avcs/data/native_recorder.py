"""Phase 2: Zero-Lag Windows Native Recorder & LeRobot v3.0 Exporter.

Captures pure-RGB desktop frames with monotonic `time.perf_counter_ns()` timestamps,
captures OS input events via Win32 Raw Input (`WM_INPUT`) without polling gaps,
binds strictly pre-action frames (`frame_present_ns <= action_event_ns - 2ms`),
curates trajectories via `TrajectoryCleaner`, audits `<5ms` sync via `QADoctor`,
and exports canonical `LeRobotV3TrajectoryEpisode` Parquet/JSONL shards.

Architecture & Privacy Invariants:
- Pure-RGB only: zero window-title scraping, zero DOM/UIA/OCR text extraction.
- Headless Linux / Kaggle import safe: zero module-level Win32/ctypes.windll calls.
"""
from __future__ import annotations

import argparse
from collections import deque
import ctypes
from dataclasses import dataclass, field
import inspect
import io
import json
import logging
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple, Union
import uuid

import numpy as np
from PIL import Image

from avcs.data.lerobot_v3 import (
    LeRobotV3TrajectoryEpisode,
    QADoctor,
    TrajectoryCleaner,
    load_lerobot_v3_shards,
    save_lerobot_v3_shards,
)
from avcs.runtime.capture_adapter import (
    BaseCaptureAdapter,
    DisplayGeometry,
    InteractiveSyntheticCaptureAdapter,
    SyntheticCaptureAdapter,
)

logger = logging.getLogger("avcs.data.native_recorder")

# Canonical 10-action vocabulary matching avcs.data.lerobot_v3 & train_vla_gui_actor
ACTION_LEFT_CLICK = 0
ACTION_RIGHT_CLICK = 1
ACTION_DOUBLE_CLICK = 2
ACTION_MOVE = 3
ACTION_DRAG = 4
ACTION_SCROLL = 5
ACTION_HOTKEY = 6
ACTION_TYPE = 7
ACTION_WAIT = 8
ACTION_STOP = 9
ACTION_VOCAB_10: Tuple[str, ...] = (
    "left_click",
    "right_click",
    "double_click",
    "mouse_move",
    "drag_start",
    "scroll",
    "hotkey",
    "type_text",
    "wait",
    "stop",
)

# Win32 Raw Input constants (used only inside Windows runtime paths)
WM_INPUT = 0x00FF
WM_CLOSE = 0x0010
WM_DESTROY = 0x0002
RIM_TYPEMOUSE = 0
RIM_TYPEKEYBOARD = 1
RID_INPUT = 0x10000003
RIDEV_INPUTSINK = 0x00000100

RI_MOUSE_LEFT_BUTTON_DOWN = 0x0001
RI_MOUSE_LEFT_BUTTON_UP = 0x0002
RI_MOUSE_RIGHT_BUTTON_DOWN = 0x0004
RI_MOUSE_RIGHT_BUTTON_UP = 0x0008
RI_MOUSE_WHEEL = 0x0400
RI_MOUSE_HWHEEL = 0x0800
RI_KEY_BREAK = 0x0001

VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_ESCAPE = 0x1B
VK_RETURN = 0x0D
VK_TAB = 0x09
VK_BACK = 0x08
VK_SPACE = 0x20
VK_F12 = 0x7B

# Poll static WGC state at 50 Hz to keep verified-frame freshness inside the
# separate 25 ms operational budget without hammering a notification-driven API.
WGC_STATIC_VERIFY_INTERVAL_S = 0.020


@dataclass
class CapturedFrame:
    """Single monotonic pre-action frame entry stored in the ring buffer."""

    seq: int
    present_ns: int
    width: int
    height: int
    dpi_scale: float
    preview_32x32: np.ndarray
    image_bytes: bytes = b""
    raw_rgb: Optional[np.ndarray] = None
    raw_bgra: Optional[np.ndarray] = None
    bound: bool = False
    _encode_size: Optional[Tuple[int, int]] = None
    _jpeg_quality: int = 85
    last_verified_ns: int = 0

    def __post_init__(self) -> None:
        if self.last_verified_ns < self.present_ns:
            self.last_verified_ns = self.present_ns

    def ensure_jpeg_bytes(self) -> bytes:
        """Lazily converts BGRA if needed and compresses to JPEG only when bound to an action step."""
        if self.image_bytes:
            return self.image_bytes
        rgb = self.raw_rgb
        if rgb is None and self.raw_bgra is not None:
            rgb = _wgc_frame_to_rgb(self.raw_bgra)
        if rgb is None:
            return b""
        pil = Image.fromarray(rgb, mode="RGB")
        if self._encode_size is not None and pil.size != self._encode_size:
            pil = pil.resize(self._encode_size, Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=self._jpeg_quality)
        self.image_bytes = buf.getvalue()
        self.raw_rgb = None
        self.raw_bgra = None
        return self.image_bytes


@dataclass(frozen=True)
class RawInputEvent:
    """Normalized low-latency OS input event timestamped with `perf_counter_ns()`."""

    event_ns: int
    kind: str  # mouse_move, left_down, left_up, right_down, right_up, double_click, wheel, key_down, key_up, stop
    screen_xy: Tuple[int, int] = (0, 0)
    wheel_delta: Tuple[float, float] = (0.0, 0.0)
    vk_code: int = 0
    char: str = ""
    modifiers: Tuple[str, ...] = ()


def _default_double_click_window_ns() -> int:
    if sys.platform == "win32":
        try:
            ms = int(ctypes.windll.user32.GetDoubleClickTime())
            if 50 <= ms <= 5000:
                return ms * 1_000_000
        except Exception:
            pass
    return 500_000_000


@dataclass
class RecorderConfig:
    """Configuration for ZeroLagWindowsRecorder."""

    task_instruction: str = "Complete desktop workflow cleanly"
    backend: str = "auto"  # auto, wgc, dxgi, gdi, mss, synthetic
    target_fps: float = 240.0
    # Phase 2 Gate 2 is strict: an episode is clean only when sync P95 is <5 ms.
    max_sync_target_ms: float = 5.0
    min_pre_action_margin_ns: int = 2_000_000
    jpeg_quality: int = 85
    capture_size: Optional[Tuple[int, int]] = None  # optional (W, H) resize at encode
    ring_capacity: int = 128
    min_drag_px: float = 25.0
    min_move_px: float = 24.0
    double_click_window_ns: int = field(default_factory=_default_double_click_window_ns)
    idle_wait_interval_ns: int = 1_000_000_000
    retain_recovery_fraction: float = 0.12
    redact_boxes_norm: Optional[Sequence[Tuple[float, float, float, float]]] = None
    os_platform: str = "windows"


def _enable_windows_dpi_awareness() -> float:
    """Enables Per-Monitor DPI Awareness v2 on Windows and returns the active display DPI scale."""
    if sys.platform != "win32":
        return 1.0
    try:
        user32 = ctypes.windll.user32
        try:
            user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except Exception:
            try:
                user32.SetProcessDPIAware()
            except Exception:
                pass
        try:
            dpi = int(user32.GetDpiForSystem())
            if dpi > 0:
                return float(dpi) / 96.0
        except Exception:
            pass
    except Exception:
        pass
    return 1.0


def _set_windows_timer_throttling(disable_throttling: bool) -> bool:
    """Preserves 1ms Win32 timer resolution when the recorder terminal is minimized or backgrounded."""
    if sys.platform != "win32":
        return False
    try:
        from ctypes import wintypes

        class _ProcessPowerThrottlingState(ctypes.Structure):
            _fields_ = [
                ("Version", wintypes.ULONG),
                ("ControlMask", wintypes.ULONG),
                ("StateMask", wintypes.ULONG),
            ]

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.SetProcessInformation.restype = wintypes.BOOL
        control_mask = 0x5 if disable_throttling else 0x0
        state = _ProcessPowerThrottlingState(1, control_mask, 0)
        return bool(k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)))
    except Exception:
        return False


class _MSSCaptureAdapter(BaseCaptureAdapter):
    """Lightweight fallback capture adapter backed by `mss` when selected."""

    def __init__(self) -> None:
        self._sct: Any = None
        self._geo: Optional[DisplayGeometry] = None

    def open(self) -> "_MSSCaptureAdapter":
        import mss

        self._sct = mss.mss()
        mon = self._sct.monitors[0]
        self._geo = DisplayGeometry(
            virtual_left=int(mon["left"]),
            virtual_top=int(mon["top"]),
            virtual_width=int(mon["width"]),
            virtual_height=int(mon["height"]),
            dpi_scale=1.0,
            is_primary=True,
        )
        return self

    def grab(self) -> np.ndarray:
        if self._sct is None:
            self.open()
        raw = self._sct.grab(self._sct.monitors[0])
        bgra = np.frombuffer(raw.bgra, dtype=np.uint8).reshape((raw.height, raw.width, 4))
        return bgra[:, :, 2::-1].copy()

    def close(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            finally:
                self._sct = None

    def get_geometry(self) -> DisplayGeometry:
        if self._geo is None:
            self.open()
        assert self._geo is not None
        return self._geo

    def supported_modes(self) -> List[str]:
        return ["mss_bgra_rgb"]


class _DXGICaptureAdapter(BaseCaptureAdapter):
    """Optional zero-copy Desktop Duplication backend when `dxcam` is installed."""

    def __init__(self) -> None:
        self._cam: Any = None
        self._geo: Optional[DisplayGeometry] = None
        self._last_rgb: Optional[np.ndarray] = None
        self._last_cap_ns: int = 0
        self._frame_seq: int = 0

    def open(self) -> "_DXGICaptureAdapter":
        import dxcam  # type: ignore[import-not-found]

        self._cam = dxcam.create(output_color="RGB")
        w, h = self._cam.width, self._cam.height
        self._geo = DisplayGeometry(0, 0, int(w), int(h), 1.0, True)
        return self

    def grab_with_timestamp(self, timeout_s: float = 0.016) -> Tuple[np.ndarray, int, int]:
        """Returns `(rgb, present_ns, frame_seq)` advancing `frame_seq` only on DXGI updates (D-008)."""
        del timeout_s
        if self._cam is None:
            self.open()
        frame = self._cam.grab()
        now_ns = time.perf_counter_ns()
        if frame is not None:
            self._last_rgb = np.asarray(frame, dtype=np.uint8)
            self._last_cap_ns = now_ns
            self._frame_seq += 1
        elif self._last_rgb is None:
            raise RuntimeError("DXGI returned empty frame before initial capture")
        return self._last_rgb, self._last_cap_ns, self._frame_seq

    def grab(self) -> np.ndarray:
        rgb, _, _ = self.grab_with_timestamp()
        return rgb

    def close(self) -> None:
        if self._cam is not None:
            try:
                del self._cam
            finally:
                self._cam = None

    def get_geometry(self) -> DisplayGeometry:
        if self._geo is None:
            self.open()
        assert self._geo is not None
        return self._geo

    def supported_modes(self) -> List[str]:
        return ["dxgi_desktop_duplication"]


class _WGCCaptureAdapter(BaseCaptureAdapter):
    """Windows.Graphics.Capture (`windows_capture`) zero-lag backend when installed."""

    def __init__(self) -> None:
        self._bgra_slots: List[Optional[np.ndarray]] = [None, None, None]
        self._latest_slot: int = -1
        self._reader_slot: int = -1
        self._latest: Optional[np.ndarray] = None
        self._latest_ns: int = 0
        self._frame_seq: int = 0
        self._cached_rgb: Optional[np.ndarray] = None
        self._cached_rgb_seq: int = 0
        self._prev_cv2_threads: Optional[int] = None
        self._lock = threading.Lock()
        self._frame_changed = threading.Condition(self._lock)
        self._last_grabbed_seq: int = 0
        self._event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._control: Any = None
        self._geo: Optional[DisplayGeometry] = None

    def open(self) -> "_WGCCaptureAdapter":
        dpi_scale = _enable_windows_dpi_awareness()
        from windows_capture import CaptureControl, Frame, InternalCaptureControl, WindowsCapture  # type: ignore[import-not-found]

        # OpenCV defaults to spinning a full CPU thread pool per cvtColor call,
        # inflating process CPU overhead on desktop-sized frames.
        try:
            import cv2

            prev_threads = int(cv2.getNumThreads())
            if prev_threads != 0:
                self._prev_cv2_threads = prev_threads
                cv2.setNumThreads(0)
        except Exception:
            self._prev_cv2_threads = None

        capture = WindowsCapture(cursor_capture=True, draw_border=False)

        @capture.event
        def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl) -> None:
            captured_ns = time.perf_counter_ns()
            self._control = capture_control
            src = np.asarray(frame.frame_buffer, dtype=np.uint8)
            if src.ndim != 3 or src.shape[2] not in (3, 4):
                raise ValueError(f"Expected HxWx3/4 WGC frame, got {src.shape}")

            # Copy into a free preallocated raw slot and defer BGRA->RGB conversion
            # until a consumer actually reads the frame.
            with self._frame_changed:
                cur_latest = self._latest_slot
                cur_reader = self._reader_slot
            write_slot = 0
            for cand in (0, 1, 2):
                if cand != cur_latest and cand != cur_reader:
                    write_slot = cand
                    break
            slot = self._bgra_slots[write_slot]
            if slot is None or slot.shape != src.shape:
                slot = np.empty_like(src)
                self._bgra_slots[write_slot] = slot
            np.copyto(slot, src)

            with self._frame_changed:
                self._latest_slot = write_slot
                self._latest_ns = captured_ns
                self._frame_seq += 1
                if self._geo is None:
                    self._geo = DisplayGeometry(0, 0, int(src.shape[1]), int(src.shape[0]), dpi_scale, True)
                self._frame_changed.notify_all()
            self._event.set()

        @capture.event
        def on_closed() -> None:
            pass

        def _run() -> None:
            capture.start()

        self._thread = threading.Thread(target=_run, name="AVCS-WGCCapture", daemon=True)
        self._thread.start()
        self._event.wait(timeout=3.0)
        if self._geo is None:
            self.close()
            raise RuntimeError("Windows.Graphics.Capture did not deliver initial frame within 3s")
        return self

    def _wait_ready_locked(self, timeout_s: float) -> None:
        if timeout_s > 0.0 and self._frame_seq <= self._last_grabbed_seq:
            self._frame_changed.wait(timeout=timeout_s)
        if self._latest_slot < 0 and self._latest is None:
            raise RuntimeError("No WGC frame buffered")

    def grab_raw_with_timestamp(
        self,
        timeout_s: float = 0.0,
        *,
        last_seq: int = -1,
        buffer_provider: Optional[Callable[[Tuple[int, ...], Any], np.ndarray]] = None,
    ) -> Tuple[Optional[np.ndarray], int, int, str]:
        """Waits up to `timeout_s`; returns `(None, latest_ns, seq, fmt)` when `seq == last_seq`."""
        if self._thread is None and self._latest_slot < 0 and self._latest is None:
            self.open()
        with self._frame_changed:
            self._wait_ready_locked(timeout_s)
            seq = self._frame_seq
            latest_ns = self._latest_ns
            self._last_grabbed_seq = seq
            if seq == last_seq:
                fmt = "rgb" if self._latest_slot < 0 else "bgra"
                return None, latest_ns, seq, fmt
            if self._latest_slot < 0:
                assert self._latest is not None
                return self._latest, latest_ns, seq, "rgb"
            self._reader_slot = self._latest_slot
            slot_buf = self._bgra_slots[self._reader_slot]

        try:
            assert slot_buf is not None
            if buffer_provider is not None:
                raw_copy = buffer_provider(slot_buf.shape, slot_buf.dtype)
                np.copyto(raw_copy, slot_buf)
            else:
                raw_copy = slot_buf.copy()
            fmt = "bgra" if raw_copy.shape[2] == 4 else "bgr"
        finally:
            with self._frame_changed:
                self._reader_slot = -1
        return raw_copy, latest_ns, seq, fmt

    def grab_with_timestamp(self, timeout_s: float = 0.0) -> Tuple[np.ndarray, int, int]:
        """Waits up to `timeout_s` for a fresh WGC callback and returns (rgb, captured_ns, seq)."""
        if self._thread is None and self._latest_slot < 0 and self._latest is None:
            self.open()
        with self._frame_changed:
            self._wait_ready_locked(timeout_s)
            seq = self._frame_seq
            latest_ns = self._latest_ns
            self._last_grabbed_seq = seq
            if self._latest_slot < 0:
                assert self._latest is not None
                return self._latest, latest_ns, seq
            if self._cached_rgb is not None and self._cached_rgb_seq == seq:
                return self._cached_rgb, latest_ns, seq
            self._reader_slot = self._latest_slot
            slot_buf = self._bgra_slots[self._reader_slot]

        try:
            assert slot_buf is not None
            rgb = _wgc_frame_to_rgb(slot_buf)
            with self._frame_changed:
                if seq == self._frame_seq or self._cached_rgb_seq < seq:
                    self._cached_rgb = rgb
                    self._cached_rgb_seq = seq
        finally:
            with self._frame_changed:
                self._reader_slot = -1
        return rgb, latest_ns, seq

    def grab(self) -> np.ndarray:
        rgb, _, _ = self.grab_with_timestamp(timeout_s=0.0)
        return rgb.copy()

    def close(self) -> None:
        if self._control is not None:
            try:
                self._control.stop()
            except Exception:
                pass
            self._control = None
        if self._prev_cv2_threads is not None:
            try:
                import cv2

                cv2.setNumThreads(self._prev_cv2_threads)
            except Exception:
                pass
            self._prev_cv2_threads = None

    def get_geometry(self) -> DisplayGeometry:
        if self._geo is None:
            self.open()
        assert self._geo is not None
        return self._geo

    def supported_modes(self) -> List[str]:
        return ["windows_graphics_capture"]


def _wgc_frame_to_rgb(frame_buffer: np.ndarray) -> np.ndarray:
    """Convert a WindowsCapture BGRA/BGR buffer to an owned contiguous RGB frame."""
    import cv2

    source = np.asarray(frame_buffer, dtype=np.uint8)
    if source.ndim != 3 or source.shape[2] not in (3, 4):
        raise ValueError(f"Expected HxWx3/4 WGC frame, got {source.shape}")
    code = cv2.COLOR_BGRA2RGB if source.shape[2] == 4 else cv2.COLOR_BGR2RGB
    return cv2.cvtColor(source, code)


def select_capture_backend(
    backend: str = "auto",
    width: int = 1280,
    height: int = 800,
) -> Tuple[str, BaseCaptureAdapter]:
    """Selects the fastest available capture adapter cleanly without failing imports on Linux."""
    req = (backend or "auto").strip().lower()
    if req == "synthetic":
        return "synthetic", InteractiveSyntheticCaptureAdapter(width=width, height=height)

    if sys.platform != "win32" and req == "auto":
        return "synthetic", InteractiveSyntheticCaptureAdapter(width=width, height=height)

    _enable_windows_dpi_awareness()

    candidates: List[str]
    if req == "auto":
        candidates = ["wgc", "dxgi", "gdi", "mss"]
    else:
        candidates = [req]

    errors: List[str] = []
    for cand in candidates:
        try:
            if cand == "wgc":
                adp: BaseCaptureAdapter = _WGCCaptureAdapter().open()
                return "wgc", adp
            if cand == "dxgi":
                adp = _DXGICaptureAdapter().open()
                return "dxgi", adp
            if cand == "gdi":
                from avcs.runtime.capture_adapter import Win32GDICaptureAdapter

                adp = Win32GDICaptureAdapter().open()
                return "gdi", adp
            if cand == "mss":
                adp = _MSSCaptureAdapter().open()
                return "mss", adp
        except Exception as exc:
            errors.append(f"{cand}: {exc}")

    if req == "auto":
        return "synthetic", InteractiveSyntheticCaptureAdapter(width=width, height=height)
    raise RuntimeError(f"Requested capture backend '{req}' unavailable ({'; '.join(errors)})")


_PREVIEW_GRID_CACHE: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}


class PreActionFrameRingBuffer:
    """Thread-safe monotonic ring buffer binding pre-action frames to input events."""

    def __init__(
        self,
        capacity: int = 128,
        jpeg_quality: int = 85,
        encode_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        self._frames: Deque[CapturedFrame] = deque(maxlen=max(4, int(capacity)))
        self._lock = threading.Lock()
        self._jpeg_quality = int(jpeg_quality)
        self._encode_size = encode_size
        self._last_present_ns = 0
        self._seq = 0

    @staticmethod
    def _downscale_32x32(frame: np.ndarray, *, pixel_format: str = "rgb") -> np.ndarray:
        h, w = int(frame.shape[0]), int(frame.shape[1])
        grid = _PREVIEW_GRID_CACHE.get((h, w))
        if grid is None:
            ys = np.linspace(0, max(0, h - 1), 32, dtype=np.int64)
            xs = np.linspace(0, max(0, w - 1), 32, dtype=np.int64)
            grid = (ys, xs)
            _PREVIEW_GRID_CACHE[(h, w)] = grid
        ys, xs = grid
        sampled = frame[np.ix_(ys, xs)]
        if pixel_format in ("bgra", "bgr"):
            sampled = sampled[:, :, 2::-1]
        return sampled.astype(np.float32)

    def push_frame(
        self,
        rgb: np.ndarray,
        dpi_scale: float = 1.0,
        present_ns: Optional[int] = None,
        *,
        copy_rgb: bool = True,
        cached_preview: Optional[np.ndarray] = None,
        pixel_format: str = "rgb",
    ) -> CapturedFrame:
        fmt = str(pixel_format).lower()
        if fmt not in ("rgb", "bgra", "bgr"):
            raise ValueError(f"Unsupported pixel_format {pixel_format!r}")
        expected_channels = (4,) if fmt == "bgra" else (3,)
        if rgb.ndim != 3 or rgb.shape[2] not in expected_channels:
            raise ValueError(f"Expected {fmt.upper()} frame, got shape {rgb.shape}")
        preview = cached_preview if cached_preview is not None else self._downscale_32x32(rgb, pixel_format=fmt)
        raw_ref = rgb.copy() if copy_rgb else rgb
        raw_ns = time.perf_counter_ns() if present_ns is None else int(present_ns)
        with self._lock:
            mono_ns = max(raw_ns, self._last_present_ns + 1)
            self._last_present_ns = mono_ns
            self._seq += 1
            entry = CapturedFrame(
                seq=self._seq,
                present_ns=mono_ns,
                width=int(rgb.shape[1]),
                height=int(rgb.shape[0]),
                dpi_scale=float(dpi_scale),
                preview_32x32=preview,
                raw_rgb=raw_ref if fmt == "rgb" else None,
                raw_bgra=raw_ref if fmt in ("bgra", "bgr") else None,
                _encode_size=self._encode_size,
                _jpeg_quality=self._jpeg_quality,
                last_verified_ns=mono_ns,
            )
            self._frames.append(entry)
            return entry

    def mark_latest_verified(
        self,
        poll_ns: Optional[int] = None,
        *,
        expected_seq: Optional[int] = None,
    ) -> Optional[int]:
        """Advances `last_verified_ns` on the latest unchanged frame without storing duplicate pixels."""
        ts = time.perf_counter_ns() if poll_ns is None else int(poll_ns)
        with self._lock:
            if not self._frames:
                return None
            latest = self._frames[-1]
            if expected_seq is not None and latest.seq != expected_seq:
                return None
            latest.last_verified_ns = max(latest.last_verified_ns, latest.present_ns, ts)
            return latest.last_verified_ns

    def acquire_buffer(self, shape: Tuple[int, ...], dtype: Any = np.uint8) -> np.ndarray:
        """Reuses an unbound evicted ring buffer slot when full, avoiding fresh allocations."""
        with self._lock:
            maxlen = self._frames.maxlen
            if maxlen is not None and len(self._frames) >= maxlen:
                oldest = self._frames[0]
                if not oldest.bound:
                    buf = oldest.raw_bgra if oldest.raw_bgra is not None else oldest.raw_rgb
                    if buf is not None and buf.shape == shape and buf.dtype == dtype:
                        self._frames.popleft()
                        oldest.raw_bgra = None
                        oldest.raw_rgb = None
                        return buf
        return np.empty(shape, dtype=dtype)

    def bind_pre_action_frame(
        self,
        action_event_ns: int,
        min_margin_ns: int = 2_000_000,
    ) -> Optional[CapturedFrame]:
        """Returns the newest captured frame strictly preceding `action_event_ns - min_margin_ns`."""
        deadline_ns = int(action_event_ns) - int(min_margin_ns)
        with self._lock:
            for frame in reversed(self._frames):
                if frame.present_ns <= deadline_ns:
                    frame.bound = True
                    return frame
        return None

    def latest_frame(self) -> Optional[CapturedFrame]:
        with self._lock:
            return self._frames[-1] if self._frames else None

    @staticmethod
    def compute_pixel_diff_ratio(
        prev_frame: Optional[CapturedFrame],
        curr_frame: CapturedFrame,
    ) -> float:
        if prev_frame is None:
            return 0.01
        delta = np.abs(curr_frame.preview_32x32 - prev_frame.preview_32x32).mean() / 255.0
        return float(min(1.0, max(0.0, delta)))


_STOP_COMBOS = frozenset({"ctrl+shift+f12", "alt+ctrl+x"})


def is_stop_hotkey_combo(vk_code: int, modifiers: Sequence[str]) -> bool:
    """Return True for recorder stop hotkeys (Ctrl+Alt+X or Ctrl+Shift+F12)."""
    _, combo, _ = _vk_to_label_and_char(vk_code, sorted(modifiers))
    return combo in _STOP_COMBOS


def _vk_to_label_and_char(vk_code: int, modifiers: Sequence[str]) -> Tuple[bool, str, str]:
    """Maps a Win32 virtual key code cleanly into (is_hotkey, hotkey_label, typed_char)."""
    ctrl_or_alt = any(m in ("ctrl", "alt", "win") for m in modifiers)
    special_names = {
        VK_ESCAPE: "esc",
        VK_RETURN: "enter",
        VK_TAB: "tab",
        VK_BACK: "backspace",
        VK_F12: "f12",
        0x5B: "win",
        0x5C: "win",
        0x2E: "delete",
        0x24: "home",
        0x23: "end",
        0x25: "left",
        0x26: "up",
        0x27: "right",
        0x28: "down",
    }
    if vk_code in special_names:
        key_name = special_names[vk_code]
        combo = "+".join([*modifiers, key_name]) if modifiers else key_name
        return True, combo, ""

    if ord("A") <= vk_code <= ord("Z"):
        ch = chr(vk_code).lower() if "shift" not in modifiers else chr(vk_code)
        if ctrl_or_alt:
            combo = "+".join([*modifiers, chr(vk_code).lower()])
            return True, combo, ""
        return False, "", ch

    if ord("0") <= vk_code <= ord("9"):
        shift_digits = ")!@#$%^&*("
        ch = shift_digits[vk_code - ord("0")] if "shift" in modifiers else chr(vk_code)
        if ctrl_or_alt:
            return True, "+".join([*modifiers, chr(vk_code)]), ""
        return False, "", ch

    oem_chars = {
        0xBA: (";", ":"),
        0xBB: ("=", "+"),
        0xBC: (",", "<"),
        0xBD: ("-", "_"),
        0xBE: (".", ">"),
        0xBF: ("/", "?"),
        0xC0: ("`", "~"),
        0xDB: ("[", "{"),
        0xDC: ("\\", "|"),
        0xDD: ("]", "}"),
        0xDE: ("'", '"'),
    }
    if vk_code in oem_chars:
        unshifted, shifted = oem_chars[vk_code]
        ch = shifted if "shift" in modifiers else unshifted
        if ctrl_or_alt:
            return True, "+".join([*modifiers, unshifted]), ""
        return False, "", ch

    if vk_code == VK_SPACE and not ctrl_or_alt:
        return False, "", " "

    if ctrl_or_alt:
        return True, "+".join([*modifiers, f"vk_{vk_code}"]), ""
    return False, "", ""


class Win32RawInputListener:
    """Dedicated message-only window (`HWND_MESSAGE`) listening for Win32 `WM_INPUT`."""

    def __init__(self, event_queue: queue.Queue[RawInputEvent]) -> None:
        if sys.platform != "win32":
            raise OSError("Win32RawInputListener requires Windows OS.")
        self._queue = event_queue
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._hwnd: int = 0
        self._error: Optional[BaseException] = None
        self._down_mods: set[str] = set()

    def start(self) -> None:
        if self._thread is not None:
            return
        _enable_windows_dpi_awareness()
        self._thread = threading.Thread(target=self._run_message_loop, name="AVCS-RawInput", daemon=True)
        self._thread.start()
        self._ready_event.wait(timeout=3.0)
        if self._error is not None:
            raise RuntimeError(f"Win32RawInputListener failed to initialize: {self._error}")

    def stop(self) -> None:
        self._stop_event.set()
        if self._hwnd:
            try:
                ctypes.windll.user32.PostMessageW(self._hwnd, WM_CLOSE, 0, 0)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def _run_message_loop(self) -> None:
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        LRESULT = ctypes.c_ssize_t
        WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

        class WNDCLASSEXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.UINT),
                ("style", wintypes.UINT),
                ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HANDLE),
                ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR),
                ("hIconSm", wintypes.HICON),
            ]

        class RAWINPUTDEVICE(ctypes.Structure):
            _fields_ = [
                ("usUsagePage", wintypes.USHORT),
                ("usUsage", wintypes.USHORT),
                ("dwFlags", wintypes.DWORD),
                ("hwndTarget", wintypes.HWND),
            ]

        class RAWINPUTHEADER(ctypes.Structure):
            _fields_ = [
                ("dwType", wintypes.DWORD),
                ("dwSize", wintypes.DWORD),
                ("hDevice", wintypes.HANDLE),
                ("wParam", wintypes.WPARAM),
            ]

        class RAWMOUSE_BUTTONS(ctypes.Structure):
            _fields_ = [
                ("usButtonFlags", wintypes.USHORT),
                ("usButtonData", wintypes.USHORT),
            ]

        class RAWMOUSE_UNION(ctypes.Union):
            _fields_ = [("ulButtons", wintypes.ULONG), ("buttons", RAWMOUSE_BUTTONS)]

        class RAWMOUSE(ctypes.Structure):
            _fields_ = [
                ("usFlags", wintypes.USHORT),
                ("u", RAWMOUSE_UNION),
                ("ulRawButtons", wintypes.ULONG),
                ("lLastX", wintypes.LONG),
                ("lLastY", wintypes.LONG),
                ("ulExtraInformation", wintypes.ULONG),
            ]

        class RAWKEYBOARD(ctypes.Structure):
            _fields_ = [
                ("MakeCode", wintypes.USHORT),
                ("Flags", wintypes.USHORT),
                ("Reserved", wintypes.USHORT),
                ("VKey", wintypes.USHORT),
                ("Message", wintypes.UINT),
                ("ExtraInformation", wintypes.ULONG),
            ]

        class RAWINPUT_UNION(ctypes.Union):
            _fields_ = [("mouse", RAWMOUSE), ("keyboard", RAWKEYBOARD)]

        class RAWINPUT(ctypes.Structure):
            _fields_ = [("header", RAWINPUTHEADER), ("data", RAWINPUT_UNION)]

        class RAWHID_HDR(ctypes.Structure):
            _fields_ = [("dwSizeHid", wintypes.DWORD), ("dwCount", wintypes.DWORD)]

        class RID_DEVICE_INFO_HID(ctypes.Structure):
            _fields_ = [
                ("dwVendorId", wintypes.DWORD),
                ("dwProductId", wintypes.DWORD),
                ("dwVersionNumber", wintypes.DWORD),
                ("usUsagePage", wintypes.USHORT),
                ("usUsage", wintypes.USHORT),
            ]

        class RID_DEVICE_INFO_U(ctypes.Union):
            _fields_ = [("hid", RID_DEVICE_INFO_HID), ("pad", ctypes.c_byte * 24)]

        class RID_DEVICE_INFO(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.DWORD), ("dwType", wintypes.DWORD), ("u", RID_DEVICE_INFO_U)]

        class HIDP_CAPS(ctypes.Structure):
            _fields_ = [
                ("Usage", wintypes.USHORT), ("UsagePage", wintypes.USHORT),
                ("InputReportByteLength", wintypes.USHORT), ("OutputReportByteLength", wintypes.USHORT),
                ("FeatureReportByteLength", wintypes.USHORT), ("Reserved", wintypes.USHORT * 17),
                ("NumberLinkCollectionNodes", wintypes.USHORT), ("NumberInputButtonCaps", wintypes.USHORT),
                ("NumberInputValueCaps", wintypes.USHORT), ("NumberInputDataIndices", wintypes.USHORT),
                ("NumberOutputButtonCaps", wintypes.USHORT), ("NumberOutputValueCaps", wintypes.USHORT),
                ("NumberOutputDataIndices", wintypes.USHORT), ("NumberFeatureButtonCaps", wintypes.USHORT),
                ("NumberFeatureValueCaps", wintypes.USHORT), ("NumberFeatureDataIndices", wintypes.USHORT),
            ]

        class HIDP_VALUE_CAPS(ctypes.Structure):
            _fields_ = [
                ("UsagePage", wintypes.USHORT), ("ReportID", ctypes.c_ubyte),
                ("IsAlias", ctypes.c_ubyte), ("BitField", wintypes.USHORT),
                ("LinkCollection", wintypes.USHORT), ("LinkUsage", wintypes.USHORT),
                ("LinkUsagePage", wintypes.USHORT), ("IsRange", ctypes.c_ubyte),
                ("IsStringRange", ctypes.c_ubyte), ("IsDesignatorRange", ctypes.c_ubyte),
                ("IsAbsolute", ctypes.c_ubyte), ("HasNull", ctypes.c_ubyte),
                ("Reserved", ctypes.c_ubyte), ("BitSize", wintypes.USHORT),
                ("ReportCount", wintypes.USHORT), ("Reserved2", wintypes.USHORT * 5),
                ("UnitsExp", wintypes.ULONG), ("Units", wintypes.ULONG),
                ("LogicalMin", ctypes.c_long), ("LogicalMax", ctypes.c_long),
                ("PhysicalMin", ctypes.c_long), ("PhysicalMax", ctypes.c_long),
                ("UsageMin", wintypes.USHORT), ("UsageMax", wintypes.USHORT),
                ("StringMin", wintypes.USHORT), ("StringMax", wintypes.USHORT),
                ("DesignatorMin", wintypes.USHORT), ("DesignatorMax", wintypes.USHORT),
                ("DataIndexMin", wintypes.USHORT), ("DataIndexMax", wintypes.USHORT),
            ]

        class MSLLHOOKSTRUCT(ctypes.Structure):
            _fields_ = [
                ("pt", wintypes.POINT),
                ("mouseData", wintypes.DWORD),
                ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        RIM_TYPEHID = 2
        RIDI_PREPARSEDDATA = 0x20000005
        RIDI_DEVICEINFO = 0x2000000B
        HIDP_STATUS_SUCCESS = 0x00110000
        WH_MOUSE_LL = 14
        WM_MOUSEWHEEL = 0x020A
        WM_MOUSEHWHEEL = 0x020E
        HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

        hid_dll = None
        try:
            hid_dll = ctypes.windll.hid
            hid_dll.HidP_GetCaps.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            hid_dll.HidP_GetCaps.restype = ctypes.c_long
            hid_dll.HidP_GetValueCaps.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(wintypes.USHORT), ctypes.c_void_p]
            hid_dll.HidP_GetValueCaps.restype = ctypes.c_long
            hid_dll.HidP_GetUsageValue.argtypes = [
                ctypes.c_int, wintypes.USHORT, wintypes.USHORT, wintypes.USHORT,
                ctypes.POINTER(wintypes.ULONG), ctypes.c_void_p, ctypes.c_void_p, wintypes.ULONG,
            ]
            hid_dll.HidP_GetUsageValue.restype = ctypes.c_long
        except Exception:
            hid_dll = None

        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wintypes.HMODULE
        user32.RegisterClassExW.argtypes = [ctypes.c_void_p]
        user32.RegisterClassExW.restype = wintypes.ATOM
        user32.CreateWindowExW.argtypes = [
            wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
        ]
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.DestroyWindow.argtypes = [wintypes.HWND]
        user32.DestroyWindow.restype = wintypes.BOOL
        user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
        user32.UnregisterClassW.restype = wintypes.BOOL
        user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.PostMessageW.restype = wintypes.BOOL
        user32.GetMessageW.argtypes = [ctypes.c_void_p, wintypes.HWND, wintypes.UINT, wintypes.UINT]
        user32.GetMessageW.restype = wintypes.BOOL
        user32.TranslateMessage.argtypes = [ctypes.c_void_p]
        user32.TranslateMessage.restype = wintypes.BOOL
        user32.DispatchMessageW.argtypes = [ctypes.c_void_p]
        user32.DispatchMessageW.restype = LRESULT
        user32.PostQuitMessage.argtypes = [ctypes.c_int]
        user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.DefWindowProcW.restype = LRESULT
        user32.GetRawInputData.argtypes = [wintypes.HANDLE, wintypes.UINT, ctypes.c_void_p, ctypes.POINTER(wintypes.UINT), wintypes.UINT]
        user32.GetRawInputData.restype = wintypes.UINT
        user32.GetRawInputDeviceInfoW.argtypes = [wintypes.HANDLE, wintypes.UINT, ctypes.c_void_p, ctypes.POINTER(wintypes.UINT)]
        user32.GetRawInputDeviceInfoW.restype = wintypes.UINT
        user32.RegisterRawInputDevices.argtypes = [ctypes.POINTER(RAWINPUTDEVICE), wintypes.UINT, wintypes.UINT]
        user32.RegisterRawInputDevices.restype = wintypes.BOOL
        user32.GetPhysicalCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        user32.GetPhysicalCursorPos.restype = wintypes.BOOL
        user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
        user32.SetWindowsHookExW.restype = wintypes.HANDLE
        user32.UnhookWindowsHookEx.argtypes = [wintypes.HANDLE]
        user32.UnhookWindowsHookEx.restype = wintypes.BOOL
        user32.CallNextHookEx.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
        user32.CallNextHookEx.restype = LRESULT

        wheel_hook: List[Any] = [None]
        last_wheel_ns: List[int] = [0]
        last_wheel_src: List[str] = [""]
        tp_cache: Dict[int, Optional[Tuple[Any, int, float, float]]] = {}
        tp_state: Dict[str, Any] = {"prev_xy": None, "prev_ns": 0, "acc_x": 0.0, "acc_y": 0.0}

        def _get_touchpad_meta(h_dev: int) -> Optional[Tuple[Any, int, float, float]]:
            if h_dev in tp_cache:
                return tp_cache[h_dev]
            if hid_dll is None or not h_dev:
                tp_cache[h_dev] = None
                return None
            info = RID_DEVICE_INFO()
            info.cbSize = ctypes.sizeof(RID_DEVICE_INFO)
            isz = wintypes.UINT(info.cbSize)
            user32.GetRawInputDeviceInfoW(wintypes.HANDLE(h_dev), RIDI_DEVICEINFO, ctypes.byref(info), ctypes.byref(isz))
            if info.dwType != RIM_TYPEHID or info.u.hid.usUsagePage != 0x0D or info.u.hid.usUsage != 0x05:
                tp_cache[h_dev] = None
                return None
            psz = wintypes.UINT(0)
            user32.GetRawInputDeviceInfoW(wintypes.HANDLE(h_dev), RIDI_PREPARSEDDATA, None, ctypes.byref(psz))
            if psz.value <= 0:
                tp_cache[h_dev] = None
                return None
            pp = (ctypes.c_ubyte * psz.value)()
            user32.GetRawInputDeviceInfoW(wintypes.HANDLE(h_dev), RIDI_PREPARSEDDATA, pp, ctypes.byref(psz))
            caps = HIDP_CAPS()
            if (hid_dll.HidP_GetCaps(pp, ctypes.byref(caps)) & 0xFFFFFFFF) != HIDP_STATUS_SUCCESS:
                tp_cache[h_dev] = None
                return None
            vc_len = wintypes.USHORT(caps.NumberInputValueCaps)
            vcs = (HIDP_VALUE_CAPS * max(1, vc_len.value))()
            hid_dll.HidP_GetValueCaps(0, vcs, ctypes.byref(vc_len), pp)
            finger_link = 1
            x_span, y_span = 1000.0, 1000.0
            for idx_vc in range(int(vc_len.value)):
                v = vcs[idx_vc]
                if v.UsagePage == 0x01 and v.UsageMin == 0x30 and v.LinkCollection > 0:
                    finger_link = int(v.LinkCollection)
                    x_span = float(max(1, v.LogicalMax - v.LogicalMin))
                    break
            for idx_vc in range(int(vc_len.value)):
                v = vcs[idx_vc]
                if v.UsagePage == 0x01 and v.UsageMin == 0x31 and v.LinkCollection == finger_link:
                    y_span = float(max(1, v.LogicalMax - v.LogicalMin))
                    break
            meta = (pp, finger_link, x_span, y_span)
            tp_cache[h_dev] = meta
            return meta

        def _cursor_xy() -> Tuple[int, int]:
            pt = wintypes.POINT()
            if user32.GetPhysicalCursorPos(ctypes.byref(pt)):
                return int(pt.x), int(pt.y)
            return (0, 0)

        def _mouse_ll_proc(n_code: int, wparam: int, lparam: int) -> int:
            if n_code >= 0 and wparam in (WM_MOUSEWHEEL, WM_MOUSEHWHEEL) and lparam:
                now_ns = time.perf_counter_ns()
                if not (last_wheel_src[0] == "raw" and (now_ns - last_wheel_ns[0]) < 3_000_000):
                    ms = ctypes.cast(ctypes.c_void_p(int(lparam) & 0xFFFFFFFFFFFFFFFF), ctypes.POINTER(MSLLHOOKSTRUCT)).contents
                    signed_delta = ctypes.c_short((int(ms.mouseData) >> 16) & 0xFFFF).value / 120.0
                    xy = _cursor_xy()
                    last_wheel_ns[0] = now_ns
                    last_wheel_src[0] = "ll"
                    if wparam == WM_MOUSEWHEEL:
                        self._queue.put(RawInputEvent(now_ns, "wheel", screen_xy=xy, wheel_delta=(0.0, float(signed_delta))))
                    else:
                        self._queue.put(RawInputEvent(now_ns, "wheel", screen_xy=xy, wheel_delta=(float(signed_delta), 0.0)))
            return int(user32.CallNextHookEx(wheel_hook[0], n_code, wparam, lparam))

        def _wnd_proc(hwnd: int, msg: int, wparam: int, lparam: int) -> int:
            if msg == WM_INPUT:
                now_ns = time.perf_counter_ns()
                sz = wintypes.UINT(0)
                hdr_sz = ctypes.sizeof(RAWINPUTHEADER)
                h_raw = ctypes.c_void_p(int(lparam) & 0xFFFFFFFFFFFFFFFF)
                user32.GetRawInputData(h_raw, RID_INPUT, None, ctypes.byref(sz), hdr_sz)
                if sz.value > 0:
                    buf = (ctypes.c_ubyte * sz.value)()
                    copied = user32.GetRawInputData(h_raw, RID_INPUT, buf, ctypes.byref(sz), hdr_sz)
                    if copied > 0:
                        raw = ctypes.cast(buf, ctypes.POINTER(RAWINPUT)).contents
                        if raw.header.dwType == RIM_TYPEMOUSE:
                            rm = raw.data.mouse
                            flags = int(rm.u.buttons.usButtonFlags)
                            xy = _cursor_xy()
                            if flags & RI_MOUSE_LEFT_BUTTON_DOWN:
                                self._queue.put(RawInputEvent(now_ns, "left_down", screen_xy=xy))
                            if flags & RI_MOUSE_LEFT_BUTTON_UP:
                                self._queue.put(RawInputEvent(now_ns, "left_up", screen_xy=xy))
                            if flags & RI_MOUSE_RIGHT_BUTTON_DOWN:
                                self._queue.put(RawInputEvent(now_ns, "right_down", screen_xy=xy))
                            if flags & RI_MOUSE_RIGHT_BUTTON_UP:
                                self._queue.put(RawInputEvent(now_ns, "right_up", screen_xy=xy))
                            if (flags & RI_MOUSE_WHEEL) and not (last_wheel_src[0] == "ll" and (now_ns - last_wheel_ns[0]) < 3_000_000):
                                signed_delta = ctypes.c_short(rm.u.buttons.usButtonData).value / 120.0
                                last_wheel_ns[0] = now_ns
                                last_wheel_src[0] = "raw"
                                self._queue.put(RawInputEvent(now_ns, "wheel", screen_xy=xy, wheel_delta=(0.0, float(signed_delta))))
                            if (flags & RI_MOUSE_HWHEEL) and not (last_wheel_src[0] == "ll" and (now_ns - last_wheel_ns[0]) < 3_000_000):
                                signed_delta = ctypes.c_short(rm.u.buttons.usButtonData).value / 120.0
                                last_wheel_ns[0] = now_ns
                                last_wheel_src[0] = "raw"
                                self._queue.put(RawInputEvent(now_ns, "wheel", screen_xy=xy, wheel_delta=(float(signed_delta), 0.0)))
                            if not (flags & 0x0FFF) and (rm.lLastX != 0 or rm.lLastY != 0):
                                self._queue.put(RawInputEvent(now_ns, "mouse_move", screen_xy=xy))
                        elif raw.header.dwType == RIM_TYPEHID and hid_dll is not None:
                            h_dev = int(raw.header.hDevice or 0)
                            tp_meta = _get_touchpad_meta(h_dev)
                            if tp_meta is not None:
                                pp, finger_link, x_span, y_span = tp_meta
                                base_addr = ctypes.addressof(buf) + hdr_sz
                                rh_hdr = ctypes.cast(ctypes.c_void_p(base_addr), ctypes.POINTER(RAWHID_HDR)).contents
                                sz_hid = int(rh_hdr.dwSizeHid)
                                cnt_hid = int(rh_hdr.dwCount)
                                pkt_base = base_addr + ctypes.sizeof(RAWHID_HDR)
                                if sz_hid > 0 and cnt_hid > 0:
                                    for p_idx in range(cnt_hid):
                                        pkt_ptr = ctypes.c_void_p(pkt_base + p_idx * sz_hid)
                                        c_val = wintypes.ULONG(0)
                                        st_c = hid_dll.HidP_GetUsageValue(0, 0x0D, 0, 0x54, ctypes.byref(c_val), pp, pkt_ptr, sz_hid)
                                        if (st_c & 0xFFFFFFFF) != HIDP_STATUS_SUCCESS or int(c_val.value) != 2:
                                            tp_state["prev_xy"] = None
                                            tp_state["acc_x"] = 0.0
                                            tp_state["acc_y"] = 0.0
                                            continue
                                        x_val = wintypes.ULONG(0)
                                        y_val = wintypes.ULONG(0)
                                        st_x = hid_dll.HidP_GetUsageValue(0, 0x01, finger_link, 0x30, ctypes.byref(x_val), pp, pkt_ptr, sz_hid)
                                        st_y = hid_dll.HidP_GetUsageValue(0, 0x01, finger_link, 0x31, ctypes.byref(y_val), pp, pkt_ptr, sz_hid)
                                        if (st_x & 0xFFFFFFFF) == HIDP_STATUS_SUCCESS and (st_y & 0xFFFFFFFF) == HIDP_STATUS_SUCCESS:
                                            cur_xy = (int(x_val.value), int(y_val.value))
                                            prev_xy = tp_state["prev_xy"]
                                            if prev_xy is not None and (now_ns - tp_state["prev_ns"]) <= 150_000_000:
                                                tp_state["acc_x"] += (cur_xy[0] - prev_xy[0]) / x_span
                                                tp_state["acc_y"] += (cur_xy[1] - prev_xy[1]) / y_span
                                                if (abs(tp_state["acc_y"]) >= 0.015 or abs(tp_state["acc_x"]) >= 0.015) and (now_ns - last_wheel_ns[0]) > 50_000_000:
                                                    last_wheel_ns[0] = now_ns
                                                    last_wheel_src[0] = "hid"
                                                    self._queue.put(
                                                        RawInputEvent(
                                                            now_ns,
                                                            "wheel",
                                                            screen_xy=_cursor_xy(),
                                                            wheel_delta=(round(tp_state["acc_x"] * 25.0, 2), round(-tp_state["acc_y"] * 25.0, 2)),
                                                        )
                                                    )
                                                    tp_state["acc_x"] = 0.0
                                                    tp_state["acc_y"] = 0.0
                                            tp_state["prev_xy"] = cur_xy
                                            tp_state["prev_ns"] = now_ns
                        elif raw.header.dwType == RIM_TYPEKEYBOARD:
                            rk = raw.data.keyboard
                            vk = int(rk.VKey)
                            is_up = bool(int(rk.Flags) & RI_KEY_BREAK)
                            if not hasattr(self, "_down_vks"):
                                self._down_vks = set()
                            if not hasattr(self, "_win_used_as_mod"):
                                self._win_used_as_mod = False
                            mod_map = {
                                VK_CONTROL: "ctrl",
                                VK_MENU: "alt",
                                VK_SHIFT: "shift",
                                0x5B: "win",
                                0x5C: "win",
                            }
                            if vk in mod_map:
                                mname = mod_map[vk]
                                if is_up:
                                    self._down_vks.discard(vk)
                                    self._down_mods.discard(mname)
                                    if mname == "win" and not self._win_used_as_mod:
                                        self._queue.put(
                                            RawInputEvent(
                                                now_ns,
                                                "key_down",
                                                screen_xy=_cursor_xy(),
                                                vk_code=vk,
                                                char="",
                                                modifiers=(),
                                            )
                                        )
                                else:
                                    if vk in self._down_vks:
                                        return 0
                                    self._down_vks.add(vk)
                                    if mname == "win":
                                        self._win_used_as_mod = False
                                    self._down_mods.add(mname)
                            elif is_up:
                                self._down_vks.discard(vk)
                            else:
                                if vk in self._down_vks:
                                    return 0
                                self._down_vks.add(vk)
                                if "win" in self._down_mods:
                                    self._win_used_as_mod = True
                                mods = tuple(sorted(self._down_mods))
                                is_hotkey, combo, ch = _vk_to_label_and_char(vk, mods)
                                if is_stop_hotkey_combo(vk, mods):
                                    self._queue.put(RawInputEvent(now_ns, "stop", vk_code=vk, modifiers=mods))
                                elif is_hotkey or ch:
                                    self._queue.put(
                                        RawInputEvent(
                                            now_ns,
                                            "key_down",
                                            screen_xy=_cursor_xy(),
                                            vk_code=vk,
                                            char=ch,
                                            modifiers=mods,
                                        )
                                    )
                return 0
            if msg == WM_CLOSE:
                user32.DestroyWindow(hwnd)
                return 0
            if msg == WM_DESTROY:
                user32.PostQuitMessage(0)
                return 0
            return int(user32.DefWindowProcW(hwnd, msg, wparam, lparam))

        wnd_proc_cb = WNDPROC(_wnd_proc)
        h_inst = kernel32.GetModuleHandleW(None)
        cls_name = f"AVCSRawInputSink_{uuid.uuid4().hex[:8]}"
        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.lpfnWndProc = wnd_proc_cb
        wc.hInstance = h_inst
        wc.lpszClassName = cls_name

        atom = user32.RegisterClassExW(ctypes.byref(wc))
        if not atom:
            self._error = OSError("RegisterClassExW failed for RawInput sink.")
            self._ready_event.set()
            return

        HWND_MESSAGE = wintypes.HWND(-3)
        hwnd = user32.CreateWindowExW(0, cls_name, None, 0, 0, 0, 0, 0, HWND_MESSAGE, None, h_inst, None)
        if not hwnd:
            user32.UnregisterClassW(cls_name, h_inst)
            self._error = OSError("CreateWindowExW(HWND_MESSAGE) failed for RawInput sink.")
            self._ready_event.set()
            return

        self._hwnd = int(hwnd)
        devices = (RAWINPUTDEVICE * 3)()
        devices[0] = RAWINPUTDEVICE(0x01, 0x02, RIDEV_INPUTSINK, hwnd)  # Mouse
        devices[1] = RAWINPUTDEVICE(0x01, 0x06, RIDEV_INPUTSINK, hwnd)  # Keyboard
        devices[2] = RAWINPUTDEVICE(0x0D, 0x05, RIDEV_INPUTSINK, hwnd)  # Precision Touchpad
        if not user32.RegisterRawInputDevices(devices, 3, ctypes.sizeof(RAWINPUTDEVICE)):
            devices2 = (RAWINPUTDEVICE * 2)()
            devices2[0] = devices[0]
            devices2[1] = devices[1]
            if not user32.RegisterRawInputDevices(devices2, 2, ctypes.sizeof(RAWINPUTDEVICE)):
                err_code = ctypes.get_last_error()
                user32.DestroyWindow(hwnd)
                user32.UnregisterClassW(cls_name, h_inst)
                self._error = OSError(f"RegisterRawInputDevices failed (err={err_code}).")
                self._ready_event.set()
                return

        mouse_ll_cb = HOOKPROC(_mouse_ll_proc)
        wheel_hook[0] = user32.SetWindowsHookExW(WH_MOUSE_LL, mouse_ll_cb, None, 0)

        self._ready_event.set()
        msg_struct = wintypes.MSG()
        while not self._stop_event.is_set() and user32.GetMessageW(ctypes.byref(msg_struct), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg_struct))
            user32.DispatchMessageW(ctypes.byref(msg_struct))

        if wheel_hook[0]:
            try:
                user32.UnhookWindowsHookEx(wheel_hook[0])
            except Exception:
                pass
            wheel_hook[0] = None

        try:
            user32.UnregisterClassW(cls_name, h_inst)
        except Exception:
            pass
        self._hwnd = 0


class RawInputActionAssembler:
    """Converts Raw Input events + pre-action frames into canonical `LeRobotV3TrajectoryEpisode` steps."""

    def __init__(
        self,
        *,
        episode_id: str,
        geometry: DisplayGeometry,
        ring_buffer: PreActionFrameRingBuffer,
        config: RecorderConfig,
        defer_jpeg_encode: bool = False,
    ) -> None:
        self.episode_id = episode_id
        self.geometry = geometry
        self.ring_buffer = ring_buffer
        self.config = config
        self.defer_jpeg_encode = bool(defer_jpeg_encode)
        self._steps: List[LeRobotV3TrajectoryEpisode] = []
        self._bound_frames: List[CapturedFrame] = []
        self._prev_bound_frame: Optional[CapturedFrame] = None
        self._last_cursor_norm: Tuple[float, float] = (0.5, 0.5)
        self._pending_left_click: Optional[Dict[str, Any]] = None
        self._last_left_click_ns: int = -1
        self._last_left_click_norm: Tuple[float, float] = (0.5, 0.5)
        self._active_drag: Optional[Dict[str, Any]] = None
        self._last_action_event_ns: int = 0
        self.dropped_unsynced_events: int = 0

    def materialize_frames(self) -> None:
        """Encodes deferred step JPEG payloads cleanly after live recording stops."""
        for step, frame in zip(self._steps, self._bound_frames):
            if not step.image_bytes:
                step.image_bytes = frame.ensure_jpeg_bytes()

    @property
    def steps(self) -> List[LeRobotV3TrajectoryEpisode]:
        return list(self._steps)

    def _norm(self, screen_xy: Tuple[int, int]) -> Tuple[float, float]:
        return self.geometry.to_normalized(int(screen_xy[0]), int(screen_xy[1]))

    def _px_dist(self, a: Tuple[float, float], b: Tuple[float, float]) -> float:
        dx = (a[0] - b[0]) * max(1, self.geometry.virtual_width)
        dy = (a[1] - b[1]) * max(1, self.geometry.virtual_height)
        return math.hypot(dx, dy)

    def _emit_step(
        self,
        *,
        action_kind: int,
        action_event_ns: int,
        cursor_pre_xy: Tuple[float, float],
        target_xy: Tuple[float, float],
        drag_trajectory_xy: Optional[List[Tuple[float, float]]] = None,
        scroll_delta: Tuple[float, float] = (0.0, 0.0),
        hotkey_ids: Optional[List[int]] = None,
        typed_text: str = "",
        bound_frame: Optional[CapturedFrame] = None,
    ) -> Optional[LeRobotV3TrajectoryEpisode]:
        mono_event_ns = max(int(action_event_ns), self._last_action_event_ns + 1)
        frame = bound_frame or self.ring_buffer.bind_pre_action_frame(
            mono_event_ns,
            min_margin_ns=self.config.min_pre_action_margin_ns,
        )
        if frame is None:
            self.dropped_unsynced_events += 1
            return None

        # Enforce strictly monotonic frame_present_ns across steps
        if self._steps and frame.present_ns < self._steps[-1].frame_present_ns:
            self.dropped_unsynced_events += 1
            return None

        self._last_action_event_ns = mono_event_ns
        frame.bound = True
        diff_ratio = PreActionFrameRingBuffer.compute_pixel_diff_ratio(self._prev_bound_frame, frame)
        self._prev_bound_frame = frame

        deadline_ns = mono_event_ns - int(self.config.min_pre_action_margin_ns)
        raw_verified_ns = max(int(frame.present_ns), int(getattr(frame, "last_verified_ns", frame.present_ns)))
        frame_verified_ns = min(raw_verified_ns, deadline_ns) if frame.present_ns <= deadline_ns else frame.present_ns

        step = LeRobotV3TrajectoryEpisode(
            episode_id=self.episode_id,
            step_index=len(self._steps),
            video_frame_index=max(0, frame.seq - 1),
            frame_present_ns=frame.present_ns,
            frame_verified_ns=frame_verified_ns,
            action_event_ns=mono_event_ns,
            screen_width=frame.width,
            screen_height=frame.height,
            dpi_scale=frame.dpi_scale,
            os_platform=self.config.os_platform,
            task_instruction=self.config.task_instruction,
            cursor_pre_xy=cursor_pre_xy,
            action_kind=action_kind,
            target_xy=target_xy,
            drag_trajectory_xy=drag_trajectory_xy or [],
            scroll_delta=scroll_delta,
            hotkey_ids=hotkey_ids or [],
            typed_text=typed_text,
            pixel_diff_ratio=diff_ratio,
            image_bytes=b"" if self.defer_jpeg_encode else frame.ensure_jpeg_bytes(),
            task_success=True,
        )
        self._steps.append(step)
        self._bound_frames.append(frame)
        return step

    def process_event(self, ev: RawInputEvent) -> Optional[LeRobotV3TrajectoryEpisode]:
        norm_xy = self._norm(ev.screen_xy)
        kind = ev.kind

        if kind == "mouse_move":
            if self._active_drag is not None:
                self._active_drag["points"].append(norm_xy)
                self._last_cursor_norm = norm_xy
                return None
            dist_px = self._px_dist(self._last_cursor_norm, norm_xy)
            if dist_px >= self.config.min_move_px:
                pre_xy = self._last_cursor_norm
                self._last_cursor_norm = norm_xy
                return self._emit_step(
                    action_kind=ACTION_MOVE,
                    action_event_ns=ev.event_ns,
                    cursor_pre_xy=pre_xy,
                    target_xy=norm_xy,
                )
            self._last_cursor_norm = norm_xy
            return None

        if kind == "left_down":
            pre_frame = self.ring_buffer.bind_pre_action_frame(
                ev.event_ns,
                min_margin_ns=self.config.min_pre_action_margin_ns,
            )
            self._active_drag = {
                "start_ns": ev.event_ns,
                "start_xy": norm_xy,
                "pre_xy": self._last_cursor_norm,
                "points": [norm_xy],
                "bound_frame": pre_frame,
            }
            self._last_cursor_norm = norm_xy
            return None

        if kind == "left_up":
            drag_info = self._active_drag
            self._active_drag = None
            if drag_info is None:
                pre_xy = self._last_cursor_norm
                self._last_cursor_norm = norm_xy
                return self._emit_step(
                    action_kind=ACTION_LEFT_CLICK,
                    action_event_ns=ev.event_ns,
                    cursor_pre_xy=pre_xy,
                    target_xy=norm_xy,
                )

            start_xy = drag_info["start_xy"]
            onset_ns = int(drag_info["start_ns"])
            use_bound = drag_info["bound_frame"] if onset_ns > self._last_action_event_ns else None
            dist_px = self._px_dist(start_xy, norm_xy)
            self._last_cursor_norm = norm_xy
            if dist_px >= self.config.min_drag_px:
                self._pending_left_click = None
                if use_bound is None:
                    self.dropped_unsynced_events += 1
                    return None
                pts = drag_info["points"]
                if pts[-1] != norm_xy:
                    pts.append(norm_xy)
                return self._emit_step(
                    action_kind=ACTION_DRAG,
                    action_event_ns=onset_ns,
                    cursor_pre_xy=drag_info["pre_xy"],
                    target_xy=norm_xy,
                    drag_trajectory_xy=pts,
                    bound_frame=use_bound,
                )

            emit_ns = onset_ns if use_bound is not None else ev.event_ns
            pending = self._pending_left_click
            if (
                pending is not None
                and (onset_ns - int(pending["onset_ns"])) <= self.config.double_click_window_ns
                and self._px_dist(pending["norm_xy"], norm_xy) <= 4.0
                and 0 <= int(pending["idx"]) < len(self._steps)
            ):
                prev_idx = int(pending["idx"])
                prev_step = self._steps[prev_idx]
                upgraded = LeRobotV3TrajectoryEpisode(
                    episode_id=prev_step.episode_id,
                    step_index=prev_step.step_index,
                    video_frame_index=prev_step.video_frame_index,
                    frame_present_ns=prev_step.frame_present_ns,
                    frame_verified_ns=prev_step.frame_verified_ns,
                    action_event_ns=prev_step.action_event_ns,
                    screen_width=prev_step.screen_width,
                    screen_height=prev_step.screen_height,
                    dpi_scale=prev_step.dpi_scale,
                    os_platform=prev_step.os_platform,
                    task_instruction=prev_step.task_instruction,
                    subgoal_instruction=prev_step.subgoal_instruction,
                    cursor_pre_xy=prev_step.cursor_pre_xy,
                    action_kind=ACTION_DOUBLE_CLICK,
                    target_xy=norm_xy,
                    drag_trajectory_xy=prev_step.drag_trajectory_xy,
                    scroll_delta=prev_step.scroll_delta,
                    hotkey_ids=prev_step.hotkey_ids,
                    typed_text=prev_step.typed_text,
                    pixel_diff_ratio=prev_step.pixel_diff_ratio,
                    image_bytes=prev_step.image_bytes,
                    image_tensor=prev_step.image_tensor,
                    is_recovery_step=prev_step.is_recovery_step,
                    task_success=prev_step.task_success,
                )
                self._steps[prev_idx] = upgraded
                self._pending_left_click = None
                self._last_left_click_ns = 0
                return upgraded

            self._last_left_click_ns = onset_ns
            self._last_left_click_norm = norm_xy
            emitted = self._emit_step(
                action_kind=ACTION_LEFT_CLICK,
                action_event_ns=emit_ns,
                cursor_pre_xy=drag_info["pre_xy"],
                target_xy=norm_xy,
                bound_frame=use_bound,
            )
            if emitted is not None:
                self._pending_left_click = {
                    "idx": len(self._steps) - 1,
                    "onset_ns": onset_ns,
                    "norm_xy": norm_xy,
                }
            return emitted

        if kind == "double_click":
            self._pending_left_click = None
            pre_xy = self._last_cursor_norm
            self._last_cursor_norm = norm_xy
            return self._emit_step(
                action_kind=ACTION_DOUBLE_CLICK,
                action_event_ns=ev.event_ns,
                cursor_pre_xy=pre_xy,
                target_xy=norm_xy,
            )

        if kind == "right_down":
            self._pending_left_click = None
            pre_xy = self._last_cursor_norm
            self._last_cursor_norm = norm_xy
            return self._emit_step(
                action_kind=ACTION_RIGHT_CLICK,
                action_event_ns=ev.event_ns,
                cursor_pre_xy=pre_xy,
                target_xy=norm_xy,
            )

        if kind == "wheel":
            self._pending_left_click = None
            pre_xy = self._last_cursor_norm
            return self._emit_step(
                action_kind=ACTION_SCROLL,
                action_event_ns=ev.event_ns,
                cursor_pre_xy=pre_xy,
                target_xy=norm_xy,
                scroll_delta=(float(ev.wheel_delta[0]), float(ev.wheel_delta[1])),
            )

        if kind == "key_down":
            self._pending_left_click = None
            is_hotkey, combo, ch = _vk_to_label_and_char(ev.vk_code, ev.modifiers)
            if ev.char and not ev.modifiers:
                ch = ev.char
                is_hotkey = False
            if is_hotkey:
                return self._emit_step(
                    action_kind=ACTION_HOTKEY,
                    action_event_ns=ev.event_ns,
                    cursor_pre_xy=self._last_cursor_norm,
                    target_xy=self._last_cursor_norm,
                    hotkey_ids=[int(ev.vk_code)],
                    typed_text=combo,
                )
            if ch:
                return self._emit_step(
                    action_kind=ACTION_TYPE,
                    action_event_ns=ev.event_ns,
                    cursor_pre_xy=self._last_cursor_norm,
                    target_xy=self._last_cursor_norm,
                    typed_text=ch,
                )
            return None

        if kind == "stop":
            return self._emit_step(
                action_kind=ACTION_STOP,
                action_event_ns=ev.event_ns,
                cursor_pre_xy=self._last_cursor_norm,
                target_xy=self._last_cursor_norm,
            )

        return None

    def emit_idle_wait(self, event_ns: int) -> Optional[LeRobotV3TrajectoryEpisode]:
        return self._emit_step(
            action_kind=ACTION_WAIT,
            action_event_ns=event_ns,
            cursor_pre_xy=self._last_cursor_norm,
            target_xy=self._last_cursor_norm,
        )


class ZeroLagWindowsRecorder:
    """High-FPS pure-RGB screen capture + Raw Input recorder outputting LeRobot v3.0 shards."""

    def __init__(
        self,
        config: Optional[RecorderConfig] = None,
        *,
        capture_adapter: Optional[BaseCaptureAdapter] = None,
        backend_name: Optional[str] = None,
        event_queue: Optional[queue.Queue[RawInputEvent]] = None,
        use_os_raw_input: Optional[bool] = None,
    ) -> None:
        self.config = config or RecorderConfig()
        if capture_adapter is not None:
            self.backend_name = backend_name or "custom"
            self.capture = capture_adapter.open()
        else:
            self.backend_name, self.capture = select_capture_backend(self.config.backend)

        self.geometry = self.capture.get_geometry()
        self.ring_buffer = PreActionFrameRingBuffer(
            capacity=self.config.ring_capacity,
            jpeg_quality=self.config.jpeg_quality,
            encode_size=self.config.capture_size,
        )
        self.event_queue: queue.Queue[RawInputEvent] = event_queue or queue.Queue()
        self._use_os_input = (
            (sys.platform == "win32" and self.backend_name != "synthetic")
            if use_os_raw_input is None
            else bool(use_os_raw_input)
        )
        self._raw_listener: Optional[Win32RawInputListener] = None
        self._stop_event = threading.Event()
        self._capture_thread: Optional[threading.Thread] = None
        self._frames_captured = 0
        self._capture_polls = 0
        self._duplicate_frame_polls = 0

    def _capture_loop(self) -> None:
        interval_s = 1.0 / max(1.0, float(self.config.target_fps))
        has_raw_grab = callable(getattr(self.capture, "grab_raw_with_timestamp", None))
        has_ts_grab = hasattr(self.capture, "grab_with_timestamp")
        last_seq = -1
        last_ring_seq: Optional[int] = None
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            try:
                if has_raw_grab or has_ts_grab:
                    if self.backend_name == "wgc":
                        if float(self.config.max_sync_target_ms) > 5.0:
                            wait_s = max(interval_s, WGC_STATIC_VERIFY_INTERVAL_S)
                        else:
                            # Keep ~1.5ms timeout so Windows scheduler wakeup jitter + 2ms margin hold <5ms P95.
                            strict_budget_s = max(
                                0.001,
                                min(0.0018, float(self.config.max_sync_target_ms) * 0.30 / 1000.0),
                            )
                            wait_s = min(interval_s, strict_budget_s)
                    else:
                        wait_s = interval_s

                    if has_raw_grab:
                        raw_buf, cap_ns, frame_seq, pix_fmt = self.capture.grab_raw_with_timestamp(
                            timeout_s=wait_s,
                            last_seq=last_seq,
                            buffer_provider=self.ring_buffer.acquire_buffer,
                        )
                    else:
                        raw_buf, cap_ns, frame_seq = self.capture.grab_with_timestamp(timeout_s=wait_s)
                        pix_fmt = "rgb"

                    poll_ns = time.perf_counter_ns()
                    self._capture_polls += 1
                    if frame_seq != last_seq and raw_buf is not None:
                        if last_ring_seq is not None:
                            self.ring_buffer.mark_latest_verified(
                                max(0, int(cap_ns) - 1),
                                expected_seq=last_ring_seq,
                            )
                        entry = self.ring_buffer.push_frame(
                            raw_buf,
                            dpi_scale=self.geometry.dpi_scale,
                            present_ns=cap_ns,
                            copy_rgb=False,
                            pixel_format=pix_fmt,
                        )
                        last_seq = frame_seq
                        last_ring_seq = entry.seq
                        self._frames_captured += 1
                        # Confirm WGC seq is still unchanged after buffer copy/preview.
                        cur_seq = getattr(self.capture, "_frame_seq", frame_seq)
                        if cur_seq == frame_seq:
                            self.ring_buffer.mark_latest_verified(
                                time.perf_counter_ns(),
                                expected_seq=entry.seq,
                            )
                    else:
                        # Static screen: skip duplicate pixel storage, but advance
                        # last_verified_ns so staleness measures display confirmation age.
                        self._duplicate_frame_polls += 1
                        self.ring_buffer.mark_latest_verified(max(int(cap_ns), poll_ns))
                    continue
                rgb = self.capture.grab()
                self.ring_buffer.push_frame(rgb, dpi_scale=self.geometry.dpi_scale)
                self._frames_captured += 1
                self._capture_polls += 1
            except Exception as exc:
                import logging
                logging.getLogger("avcs.data.native_recorder").warning("Capture loop error: %s", exc)
            dt = time.perf_counter() - t0
            sleep_s = interval_s - dt
            if sleep_s > 0.0005:
                self._stop_event.wait(timeout=sleep_s)

    def record_session(
        self,
        *,
        duration_s: float = 10.0,
        output_dir: Optional[Union[str, Path]] = None,
        episode_id: Optional[str] = None,
        clean: bool = True,
        render_audit: bool = False,
        on_step: Optional[Callable[[LeRobotV3TrajectoryEpisode], None]] = None,
        ready_beep: bool = False,
    ) -> Dict[str, Any]:
        """Records frames + input events for `duration_s`, curates, QA-audits, and exports shards."""
        ep_id = episode_id or f"ep_{uuid.uuid4().hex[:10]}"
        assembler = RawInputActionAssembler(
            episode_id=ep_id,
            geometry=self.geometry,
            ring_buffer=self.ring_buffer,
            config=self.config,
            defer_jpeg_encode=True,
        )

        winmm = None
        throttling_disabled = False
        if sys.platform == "win32":
            throttling_disabled = _set_windows_timer_throttling(True)
            try:
                winmm = ctypes.windll.winmm
                winmm.timeBeginPeriod(1)
            except Exception:
                winmm = None

        self._frames_captured = 0
        self._capture_polls = 0
        self._duplicate_frame_polls = 0
        self._stop_event.clear()
        self._capture_thread = threading.Thread(target=self._capture_loop, name="AVCS-ZeroLagCapture", daemon=True)
        self._capture_thread.start()

        # Wait briefly for at least 1 initial frame before starting input assembly
        wait_deadline = time.perf_counter() + 2.0
        while self.ring_buffer.latest_frame() is None and time.perf_counter() < wait_deadline:
            time.sleep(0.002)

        if self._use_os_input:
            self._raw_listener = Win32RawInputListener(self.event_queue)
            self._raw_listener.start()

        end_ns = time.perf_counter_ns() + int(max(0.05, duration_s) * 1_000_000_000)
        start_ns = time.perf_counter_ns()
        process_cpu_start_s = time.process_time()
        last_activity_ns = start_ns
        stop_requested = False
        raw_events_received = 0

        try:
            if ready_beep and self._raw_listener is not None:
                if self.ring_buffer.latest_frame() is None:
                    raise RuntimeError("No initial RGB frame. Recording cancelled.")
                import winsound
                winsound.MessageBeep()
            while time.perf_counter_ns() < end_ns and not stop_requested:
                try:
                    ev = self.event_queue.get(timeout=0.02)
                    raw_events_received += 1
                    step = assembler.process_event(ev)
                    last_activity_ns = ev.event_ns
                    if step is not None and on_step is not None:
                        on_step(step)
                    if ev.kind == "stop":
                        stop_requested = True
                except queue.Empty:
                    now_ns = time.perf_counter_ns()
                    # Guardrail (D-009): never emit idle_wait while mouse button is held for a drag,
                    # otherwise _last_action_event_ns advances past drag onset and leaks post-drag frames.
                    if (
                        assembler._active_drag is None
                        and (now_ns - last_activity_ns) >= self.config.idle_wait_interval_ns
                    ):
                        step = assembler.emit_idle_wait(now_ns)
                        last_activity_ns = now_ns
                        if step is not None and on_step is not None:
                            on_step(step)
        finally:
            if self._raw_listener is not None:
                self._raw_listener.stop()
                self._raw_listener = None
            self._stop_event.set()
            if self._capture_thread is not None:
                self._capture_thread.join(timeout=2.0)
                self._capture_thread = None
            if winmm is not None:
                try:
                    winmm.timeEndPeriod(1)
                except Exception:
                    pass
            if throttling_disabled:
                _set_windows_timer_throttling(False)

        elapsed_s = max(1e-6, (time.perf_counter_ns() - start_ns) / 1_000_000_000.0)
        process_cpu_s = max(0.0, time.process_time() - process_cpu_start_s)
        logical_cpu_count = max(1, int(os.cpu_count() or 1))
        cpu_overhead_pct = (process_cpu_s / (elapsed_s * logical_cpu_count)) * 100.0
        cpu_metric_reliable = elapsed_s >= 5.0
        capture_fps = self._frames_captured / elapsed_s

        assembler.materialize_frames()
        raw_steps = assembler.steps
        if not raw_steps:
            # Ensure deterministic single WAIT/STOP terminal frame if zero input arrived
            now_ns = time.perf_counter_ns()
            s = assembler.emit_idle_wait(now_ns)
            if s is not None:
                assembler.materialize_frames()
                raw_steps = assembler.steps

        atomic_syncs = sorted(
            QADoctor._step_sync_pair_ns(s, self.config.min_pre_action_margin_ns)[0] / 1_000_000.0
            for s in raw_steps
            if s.action_kind in (ACTION_LEFT_CLICK, ACTION_RIGHT_CLICK, ACTION_DOUBLE_CLICK, ACTION_MOVE, ACTION_SCROLL, ACTION_HOTKEY, ACTION_TYPE)
        )
        atomic_p95_sync_ms = (
            atomic_syncs[(95 * len(atomic_syncs) + 99) // 100 - 1] if atomic_syncs else 0.0
        )

        if self.config.redact_boxes_norm:
            raw_steps = TrajectoryCleaner.redact_pii_regions(raw_steps, self.config.redact_boxes_norm)

        curated_steps = (
            TrajectoryCleaner.clean_trajectory(
                raw_steps,
                retain_recovery_fraction=self.config.retain_recovery_fraction,
            )
            if clean
            else raw_steps
        )
        episodes = [curated_steps] if curated_steps else []
        qa_report = QADoctor.audit_dataset(
            episodes,
            sync_target_ms=self.config.max_sync_target_ms,
            max_p95_sync_error_ms=self.config.max_sync_target_ms,
        ) if episodes else {
            "total_episodes": 0,
            "passed_episodes": 0,
            "pass_rate": 0.0,
            "p95_sync_error_ms": 0.0,
            "all_p95_sync_ms": 0.0,
            "frame_age_p95_ms": 0.0,
            "corrupted_episodes": 0,
            "quarantined_issues": {},
        }

        shard_info: Dict[str, Any] = {}
        audit_files: List[str] = []
        if output_dir is not None and episodes:
            out_path = Path(output_dir)
            chunk0 = out_path / "data" / "chunk-000"
            next_file_idx = 0
            if chunk0.is_dir():
                existing = list(chunk0.glob("file-*.parquet")) + list(chunk0.glob("file-*.jsonl"))
                for ef in existing:
                    try:
                        idx_val = int(ef.stem.split("-")[1])
                        next_file_idx = max(next_file_idx, idx_val + 1)
                    except Exception:
                        pass
            shard_info = save_lerobot_v3_shards(episodes, out_path, start_file_index=next_file_idx)
            if render_audit:
                audit_files = [
                    str(p)
                    for p in QADoctor.render_visual_replay_audit(
                        curated_steps,
                        out_path / "audit_frames",
                        max_frames=16,
                    )
                ]
            meta_dir = out_path / "meta"
            meta_dir.mkdir(parents=True, exist_ok=True)
            all_p95 = round(float(qa_report.get("all_p95_sync_ms", qa_report.get("p95_sync_error_ms", 0.0))), 3)
            frame_age_p95 = round(float(qa_report.get("frame_age_p95_ms", all_p95)), 3)
            manifest = {
                "episode_id": ep_id,
                "capture_backend": self.backend_name,
                "frames_captured": self._frames_captured,
                "capture_fps": round(capture_fps, 2),
                "process_cpu_s": round(process_cpu_s, 6),
                "cpu_overhead_pct_total_capacity": round(cpu_overhead_pct, 4),
                "logical_cpu_count": logical_cpu_count,
                "cpu_measurement_window_s": round(elapsed_s, 6),
                "cpu_metric_reliable": cpu_metric_reliable,
                "capture_polls": self._capture_polls,
                "duplicate_frame_polls": self._duplicate_frame_polls,
                "atomic_p95_sync_ms": round(atomic_p95_sync_ms, 3),
                "all_p95_sync_ms": all_p95,
                "frame_age_p95_ms": frame_age_p95,
                "raw_events_received": raw_events_received,
                "raw_step_count": len(raw_steps),
                "cleaned_step_count": len(curated_steps),
                "dropped_unsynced_events": assembler.dropped_unsynced_events,
                "qa_report": qa_report,
                "shard_info": shard_info,
                "zero_title_pure_rgb": True,
            }
            manifest_path = meta_dir / "recording_manifest.json"
            episode_records: List[Dict[str, Any]] = []
            if manifest_path.is_file():
                try:
                    previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    existing_records = previous_manifest.get("episode_records", [])
                    if isinstance(existing_records, list) and existing_records:
                        episode_records.extend(
                            entry for entry in existing_records
                            if isinstance(entry, dict) and str(entry.get("episode_id")) != ep_id
                        )
                    elif previous_manifest.get("episode_id") and previous_manifest.get("episode_id") != ep_id:
                        episode_records.append(previous_manifest)
                except (OSError, json.JSONDecodeError):
                    logger.warning("Could not read prior recording manifest; starting a fresh episode index.")

            # Keep one record per episode when several recording sessions append
            # Parquet shards to the same output directory. The legacy top-level
            # fields remain the latest session for existing readers.
            # Store a shallow snapshot; appending the mutable top-level mapping
            # itself would make manifest['episode_records'] circular below.
            current_episode_record = dict(manifest)
            current_episode_record.pop("episode_records", None)
            episode_records.append(current_episode_record)
            gate2_passed = [
                bool(
                    entry.get("qa_report", {}).get("pass_rate", 0.0) >= 1.0
                    and entry.get("qa_report", {}).get(
                        "sync_within_5ms",
                        float(entry.get("qa_report", {}).get("p95_sync_error_ms", float("inf"))) < 5.0,
                    )
                )
                for entry in episode_records
            ]
            episode_p95s = [
                float(entry.get("qa_report", {}).get("p95_sync_error_ms", float("inf")))
                for entry in episode_records
            ]
            manifest.update({
                "manifest_schema_version": 2,
                "episode_records": episode_records,
                "dataset_episode_count": len(episode_records),
                "dataset_step_count": sum(int(entry.get("cleaned_step_count", 0)) for entry in episode_records),
                "dataset_gate2_sync_pass": bool(episode_records) and all(gate2_passed),
                # Maximum per-episode P95 is a conservative upper bound; it is
                # intentionally not mislabeled as a pooled-dataset P95.
                "dataset_max_episode_p95_sync_ms": max(episode_p95s, default=0.0),
            })
            manifest_tmp = manifest_path.with_suffix(".json.tmp")
            manifest_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            manifest_tmp.replace(manifest_path)

        return {
            "episode_id": ep_id,
            "capture_backend": self.backend_name,
            "frames_captured": self._frames_captured,
            "capture_fps": round(capture_fps, 2),
            "process_cpu_s": round(process_cpu_s, 6),
            "cpu_overhead_pct_total_capacity": round(cpu_overhead_pct, 4),
            "logical_cpu_count": logical_cpu_count,
            "cpu_measurement_window_s": round(elapsed_s, 6),
            "cpu_metric_reliable": cpu_metric_reliable,
            "capture_polls": self._capture_polls,
            "duplicate_frame_polls": self._duplicate_frame_polls,
            "atomic_p95_sync_ms": round(atomic_p95_sync_ms, 3),
            "all_p95_sync_ms": round(float(qa_report.get("all_p95_sync_ms", qa_report.get("p95_sync_error_ms", 0.0))), 3),
            "frame_age_p95_ms": round(float(qa_report.get("frame_age_p95_ms", 0.0)), 3),
            "raw_events_received": raw_events_received,
            "raw_step_count": len(raw_steps),
            "cleaned_step_count": len(curated_steps),
            "dropped_unsynced_events": assembler.dropped_unsynced_events,
            "qa_report": qa_report,
            "shard_info": shard_info,
            "audit_files": audit_files,
            "steps": curated_steps,
        }

    def close(self) -> None:
        self._stop_event.set()
        if self._raw_listener is not None:
            self._raw_listener.stop()
            self._raw_listener = None
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=2.0)
            self._capture_thread = None
        try:
            self.capture.close()
        except Exception:
            pass


def run_capture_only_benchmark(
    *,
    duration_s: float = 30.0,
    backend: str = "auto",
    target_fps: float = 240.0,
    capture_adapter: Optional[BaseCaptureAdapter] = None,
    backend_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Measure native RGB capture without input listeners, action synthesis, or shard writes.

    Only sequence-aware adapters can establish fresh-frame rate. Poll-only backends
    report capture sample rate and leave fresh-frame rate unavailable. Event/frame
    synchronization is explicitly outside this capture-only measurement.
    """
    if not math.isfinite(duration_s) or duration_s < 0.1:
        raise ValueError("Capture benchmark duration must be finite and at least 0.1 seconds")
    if not math.isfinite(target_fps) or target_fps <= 0:
        raise ValueError("Capture benchmark target FPS must be finite and positive")
    if capture_adapter is None:
        if sys.platform != "win32":
            raise RuntimeError("Native Windows capture benchmark requires Windows; capture was not started")
        selected_name, capture = select_capture_backend(backend)
    else:
        selected_name = backend_name or backend
        capture = capture_adapter.open()
    if selected_name == "synthetic":
        capture.close()
        raise RuntimeError("Synthetic capture is not valid for the native Windows capture benchmark")

    # WGC's RGB accessor converts every frame, but capture-only accounting does
    # not inspect pixels. Prefer its raw sequence-aware accessor to avoid a full
    # BGRA->RGB pass while preserving the backend's timestamp and sequence.
    raw_timestamp_grab = getattr(capture, "grab_raw_with_timestamp", None)
    has_raw_sequence = callable(raw_timestamp_grab)
    timestamp_grab = getattr(capture, "grab_with_timestamp", None)
    has_sequence = has_raw_sequence or callable(timestamp_grab)
    reusable_raw_buf: Optional[np.ndarray] = None
    supports_buffer_provider = False
    if has_raw_sequence:
        try:
            supports_buffer_provider = "buffer_provider" in inspect.signature(raw_timestamp_grab).parameters
        except (TypeError, ValueError):
            supports_buffer_provider = False

    def _acquire_bench_buffer(shape: Tuple[int, ...], dtype: Any = np.uint8) -> np.ndarray:
        # Reuse one preallocated buffer just like PreActionFrameRingBuffer.acquire_buffer()
        # so 9.2 MB BGRA reads do not trigger OS heap page-faults on every frame.
        nonlocal reusable_raw_buf
        if reusable_raw_buf is None or reusable_raw_buf.shape != shape or reusable_raw_buf.dtype != dtype:
            reusable_raw_buf = np.empty(shape, dtype=dtype)
        return reusable_raw_buf

    def _sequence_sample(timeout_s: float, last_seq: int = -1) -> Tuple[Optional[np.ndarray], int, int]:
        if has_raw_sequence:
            if supports_buffer_provider:
                raw, captured_ns, sequence, _pixel_format = raw_timestamp_grab(
                    timeout_s=timeout_s,
                    last_seq=last_seq,
                    buffer_provider=_acquire_bench_buffer,
                )
            else:
                raw, captured_ns, sequence, _pixel_format = raw_timestamp_grab(
                    timeout_s=timeout_s,
                    last_seq=last_seq,
                )
            return raw, captured_ns, sequence
        assert callable(timestamp_grab)
        return timestamp_grab(timeout_s=timeout_s)
    interval_ns = max(1, int(1_000_000_000 / target_fps))
    effective_interval_ns = (
        max(interval_ns, int(WGC_STATIC_VERIFY_INTERVAL_S * 1_000_000_000))
        if selected_name == "wgc"
        else interval_ns
    )
    samples = fresh = duplicates = errors = invalid_sequences = 0
    last_sequence: Optional[int] = None
    logical_cpus = max(1, int(os.cpu_count() or 1))
    try:
        # Warm adapter initialization before starting CPU and wall-clock accounting.
        if has_sequence:
            _, _, last_sequence = _sequence_sample(interval_ns / 1e9)
            if isinstance(last_sequence, bool) or not isinstance(last_sequence, (int, np.integer)):
                raise RuntimeError("Capture backend returned a non-integer frame sequence")
            last_sequence = int(last_sequence)
        else:
            capture.grab()

        start_ns = time.perf_counter_ns()
        cpu_start_s = time.process_time()
        deadline_ns = start_ns + int(duration_s * 1e9)
        next_poll_ns = start_ns
        while time.perf_counter_ns() < deadline_ns:
            now_ns = time.perf_counter_ns()
            if now_ns < next_poll_ns:
                time.sleep(min((next_poll_ns - now_ns) / 1e9, 0.05))
                continue
            try:
                if has_sequence:
                    _, _, sequence = _sequence_sample(effective_interval_ns / 1e9, int(last_sequence))
                    samples += 1
                    if isinstance(sequence, bool) or not isinstance(sequence, (int, np.integer)):
                        invalid_sequences += 1
                    elif int(sequence) > last_sequence:
                        fresh += 1
                        last_sequence = int(sequence)
                    elif int(sequence) == last_sequence:
                        duplicates += 1
                    else:
                        # A reset or regression cannot prove a new desktop frame.
                        invalid_sequences += 1
                else:
                    capture.grab()
                    samples += 1
            except Exception:
                errors += 1
                time.sleep(min(interval_ns / 1e9, 0.01))
            next_poll_ns = max(next_poll_ns + effective_interval_ns, time.perf_counter_ns())

        elapsed_s = max(1e-9, (time.perf_counter_ns() - start_ns) / 1e9)
        process_cpu_s = max(0.0, time.process_time() - cpu_start_s)
        return {
            "benchmark": "native_windows_capture_only",
            "capture_backend": selected_name,
            "synthetic_backend": False,
            "duration_s": round(elapsed_s, 6),
            "target_poll_fps": float(target_fps),
            "effective_max_poll_fps": round(1_000_000_000 / effective_interval_ns, 3),
            "capture_samples": samples,
            "capture_sample_rate_fps": round(samples / elapsed_s, 3),
            "fresh_frame_count": fresh if has_sequence else None,
            "fresh_frame_rate_fps": round(fresh / elapsed_s, 3) if has_sequence else None,
            "fresh_frame_measurement": "backend_sequence" if has_sequence else "unavailable_backend_has_no_frame_sequence",
            "duplicate_frame_samples": duplicates if has_sequence else None,
            "invalid_sequence_samples": invalid_sequences if has_sequence else None,
            "capture_errors": errors,
            "process_cpu_s": round(process_cpu_s, 6),
            "logical_cpu_count": logical_cpus,
            "cpu_overhead_pct_total_capacity": round(process_cpu_s / (elapsed_s * logical_cpus) * 100.0, 4),
            "cpu_metric_reliable": elapsed_s >= 5.0,
            "event_sync_measured": False,
            "event_sync_status": "not_measured_capture_only_no_input_listener",
            "dataset_written": False,
            "user_input_sent": False,
        }
    finally:
        capture.close()


def run_recorder_smoke_test(
    output_dir: Union[str, Path] = "runs/phase2_recorder_smoke",
    episode_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Runs a deterministic end-to-end zero-lag recorder + Raw Input + LeRobot v3 smoke verification."""
    cfg = RecorderConfig(
        task_instruction="Open notepad and type test greeting",
        backend="synthetic",
        target_fps=500.0,
        min_pre_action_margin_ns=2_000_000,
        idle_wait_interval_ns=2_000_000_000,
        redact_boxes_norm=[(0.0, 0.0, 0.12, 0.06)],
    )
    adapter = InteractiveSyntheticCaptureAdapter(width=1280, height=800)
    ev_queue: queue.Queue[RawInputEvent] = queue.Queue()
    rec = ZeroLagWindowsRecorder(
        cfg,
        capture_adapter=adapter,
        backend_name="synthetic",
        event_queue=ev_queue,
        use_os_raw_input=False,
    )

    def _injector() -> None:
        # Align synthetic action onset times to the live frame clock. This tests
        # the <=2ms pre-action binding contract without adding arbitrary polling
        # phase jitter to the harness itself.
        time.sleep(0.03)
        templates = [
            RawInputEvent(0, "mouse_move", screen_xy=(320, 240)),
            RawInputEvent(0, "left_down", screen_xy=(320, 240)),
            RawInputEvent(0, "left_up", screen_xy=(320, 240)),
            RawInputEvent(0, "key_down", screen_xy=(320, 240), vk_code=ord("H"), char="h"),
            RawInputEvent(0, "key_down", screen_xy=(320, 240), vk_code=ord("I"), char="i"),
            RawInputEvent(0, "wheel", screen_xy=(320, 240), wheel_delta=(0.0, -2.0)),
            RawInputEvent(0, "left_down", screen_xy=(400, 300)),
            RawInputEvent(0, "mouse_move", screen_xy=(500, 360)),
            RawInputEvent(0, "left_up", screen_xy=(600, 400)),
            RawInputEvent(0, "stop", screen_xy=(600, 400)),
        ]
        last_event_ns = 0
        for template in templates:
            latest = rec.ring_buffer.latest_frame()
            if latest is None:
                continue
            # Timestamp synthetic events exactly 2 ms after the frame they are
            # intended to bind to. This avoids introducing host scheduler jitter
            # into a deterministic QA test; live input keeps its OS timestamp.
            event_ns = max(last_event_ns + 1, latest.present_ns + 2_000_000)
            while time.perf_counter_ns() < event_ns:
                time.sleep(0.0002)
            ev = RawInputEvent(
                event_ns,
                template.kind,
                screen_xy=template.screen_xy,
                wheel_delta=template.wheel_delta,
                vk_code=template.vk_code,
                char=template.char,
                modifiers=template.modifiers,
            )
            adapter.trigger_motion(0.5, 0.5)
            ev_queue.put(ev)
            last_event_ns = event_ns

    inj = threading.Thread(target=_injector, daemon=True)
    inj.start()
    try:
        res = rec.record_session(
            duration_s=1.0,
            output_dir=output_dir,
            episode_id=episode_id or f"smoke_win32_{uuid.uuid4().hex[:6]}",
            clean=True,
            render_audit=True,
        )
    finally:
        inj.join(timeout=1.0)
        rec.close()

    reloaded = load_lerobot_v3_shards(output_dir)
    res["reloaded_episodes"] = len(reloaded)
    res["reloaded_steps"] = sum(len(ep) for ep in reloaded)
    return res


def _gate2_sync_passed(qa_report: Dict[str, Any]) -> bool:
    """Return true only when every episode and aggregate sync P95 meet the strict <5ms target."""
    return bool(
        float(qa_report.get("pass_rate", 0.0)) >= 1.0
        and qa_report.get("sync_within_5ms", False)
    )


def _discover_recording_shard_dirs(root: Path) -> List[Path]:
    """Discovers LeRobot v3 shard directories (containing `data/`) under `root` without walking shard internals."""
    if not root.is_dir():
        return []
    shard_dirs: List[Path] = []
    for cur_root, dirnames, _ in os.walk(root):
        dirnames.sort()
        cur_path = Path(cur_root)
        if "data" in dirnames and (cur_path / "data").is_dir():
            shard_dirs.append(cur_path)
        dirnames[:] = [d for d in dirnames if d not in ("data", "videos", "meta", "audit_frames")]
    return sorted(shard_dirs)


def _inspect_manifest_cpu_overhead(
    shard_dir: Path,
    *,
    max_cpu_overhead_pct: float = 2.0,
) -> Dict[str, Any]:
    """Inspects recorder or exported corpus manifests for CPU telemetry."""
    manifest_path = shard_dir / "meta" / "recording_manifest.json"
    if not manifest_path.is_file():
        manifest_path = shard_dir / "manifest.json"
    if not manifest_path.is_file():
        return {
            "manifest_present": False,
            "manifest_valid": False,
            "manifest_error": None,
            "cpu_metrics_present": False,
            "records": [],
            "by_episode_id": {},
            "over_budget_records": [],
            "invalid_cpu_records": [],
            "reliable_records": 0,
            "unreliable_records": 0,
            "within_budget": True,
            "max_cpu_overhead_pct_observed": None,
            "reliable_max_cpu_overhead_pct_observed": None,
        }

    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {
            "manifest_present": True,
            "manifest_valid": False,
            "manifest_error": str(exc),
            "cpu_metrics_present": False,
            "records": [],
            "by_episode_id": {},
            "over_budget_records": [],
            "invalid_cpu_records": [],
            "reliable_records": 0,
            "unreliable_records": 0,
            "within_budget": False,
            "max_cpu_overhead_pct_observed": None,
            "reliable_max_cpu_overhead_pct_observed": None,
        }

    if not isinstance(data, dict):
        return {
            "manifest_present": True,
            "manifest_valid": False,
            "manifest_error": f"Expected JSON object in manifest, got {type(data).__name__}",
            "cpu_metrics_present": False,
            "records": [],
            "by_episode_id": {},
            "over_budget_records": [],
            "invalid_cpu_records": [],
            "reliable_records": 0,
            "unreliable_records": 0,
            "within_budget": False,
            "max_cpu_overhead_pct_observed": None,
            "reliable_max_cpu_overhead_pct_observed": None,
        }

    records_key = "episode_records" if data.get("episode_records") is not None else "episodes"
    has_ep_records = records_key in data and data[records_key] is not None
    ep_records_raw = data.get(records_key)
    if has_ep_records and (
        not isinstance(ep_records_raw, list)
        or any(not isinstance(rec, dict) for rec in ep_records_raw)
    ):
        return {
            "manifest_present": True,
            "manifest_valid": False,
            "manifest_error": f"Expected {records_key} to be a list of JSON objects",
            "cpu_metrics_present": False,
            "records": [],
            "by_episode_id": {},
            "over_budget_records": [],
            "invalid_cpu_records": [],
            "reliable_records": 0,
            "unreliable_records": 0,
            "within_budget": False,
            "max_cpu_overhead_pct_observed": None,
            "reliable_max_cpu_overhead_pct_observed": None,
        }

    using_episode_records = isinstance(ep_records_raw, list) and len(ep_records_raw) > 0
    candidate_records = list(ep_records_raw) if using_episode_records else [data]

    records: List[Dict[str, Any]] = []
    by_episode_id: Dict[str, Dict[str, Any]] = {}
    over_budget_records: List[Dict[str, Any]] = []
    invalid_cpu_records: List[Dict[str, Any]] = []
    reliable_records = 0
    unreliable_records = 0
    observed_vals: List[float] = []
    reliable_vals: List[float] = []

    for rec in candidate_records:
        if "cpu_overhead_pct_total_capacity" not in rec or rec["cpu_overhead_pct_total_capacity"] is None:
            continue
        ep_id = str(
            rec.get("episode_id") or ("" if using_episode_records else data.get("episode_id")) or ""
        )
        raw_cpu = rec["cpu_overhead_pct_total_capacity"]
        if isinstance(raw_cpu, bool) or not isinstance(raw_cpu, (int, float)):
            invalid_cpu_records.append({
                "shard_dir": str(shard_dir),
                "episode_id": ep_id,
                "raw_value": repr(raw_cpu),
            })
            continue
        cpu_pct = float(raw_cpu)
        if not math.isfinite(cpu_pct) or cpu_pct < 0.0:
            invalid_cpu_records.append({
                "shard_dir": str(shard_dir),
                "episode_id": ep_id,
                "raw_value": repr(raw_cpu),
            })
            continue

        raw_win = rec.get("cpu_measurement_window_s")
        window_s: Optional[float] = (
            float(raw_win)
            if not isinstance(raw_win, bool)
            and isinstance(raw_win, (int, float))
            and math.isfinite(float(raw_win))
            else None
        )
        raw_rel = rec.get("cpu_metric_reliable")
        if isinstance(raw_rel, bool):
            reliable = raw_rel
        else:
            reliable = window_s is not None and window_s >= 5.0

        within_budget = cpu_pct < float(max_cpu_overhead_pct)
        entry = {
            "shard_dir": str(shard_dir),
            "episode_id": ep_id,
            "cpu_overhead_pct_total_capacity": round(cpu_pct, 4),
            "cpu_metric_reliable": reliable,
            "cpu_measurement_window_s": round(window_s, 6) if window_s is not None else None,
            "within_budget": within_budget,
        }
        records.append(entry)
        if ep_id:
            by_episode_id[ep_id] = entry
        observed_vals.append(cpu_pct)
        if reliable:
            reliable_records += 1
            reliable_vals.append(cpu_pct)
        else:
            unreliable_records += 1
        if not within_budget:
            over_budget_records.append(entry)

    return {
        "manifest_present": True,
        "manifest_valid": True,
        "manifest_error": None,
        "cpu_metrics_present": bool(records or invalid_cpu_records),
        "records": records,
        "by_episode_id": by_episode_id,
        "over_budget_records": over_budget_records,
        "invalid_cpu_records": invalid_cpu_records,
        "reliable_records": reliable_records,
        "unreliable_records": unreliable_records,
        "within_budget": len(over_budget_records) == 0 and len(invalid_cpu_records) == 0,
        "max_cpu_overhead_pct_observed": round(max(observed_vals), 4) if observed_vals else None,
        "reliable_max_cpu_overhead_pct_observed": round(max(reliable_vals), 4) if reliable_vals else None,
    }


def audit_recording_corpus(
    root_dir: Union[str, Path] = "runs/recordings",
    *,
    sync_target_ms: float = 5.0,
    max_cpu_overhead_pct: float = 2.0,
    min_primitive_count: int = 10,
) -> Dict[str, Any]:
    """Read-only dataset readiness audit across a LeRobot v3 recording root.

    Scans shard directories under `root_dir` with `decode_video_frames=False`,
    validates every episode individually via `QADoctor.validate_episode`, checks
    `meta/recording_manifest.json` or exported `manifest.json` for CPU overhead
    when present, flags mixed failing+passing shard directories, and aggregates
    10-primitive counts across passing episodes. Never creates, modifies, or
    decodes video files.
    """
    if isinstance(sync_target_ms, bool) or not isinstance(sync_target_ms, (int, float)):
        raise ValueError("sync_target_ms must be a finite positive number")
    if isinstance(max_cpu_overhead_pct, bool) or not isinstance(max_cpu_overhead_pct, (int, float)):
        raise ValueError("max_cpu_overhead_pct must be a finite positive number")
    if isinstance(min_primitive_count, bool) or not isinstance(min_primitive_count, int):
        raise ValueError("min_primitive_count must be a non-negative integer")
    eff_sync_ms = float(sync_target_ms)
    eff_cpu_pct = float(max_cpu_overhead_pct)
    eff_min_prim = int(min_primitive_count)
    if not math.isfinite(eff_sync_ms) or eff_sync_ms <= 0.0:
        raise ValueError("sync_target_ms must be finite and positive")
    if not math.isfinite(eff_cpu_pct) or eff_cpu_pct <= 0.0:
        raise ValueError("max_cpu_overhead_pct must be finite and positive")
    if eff_min_prim < 0:
        raise ValueError("min_primitive_count must be non-negative")

    root = Path(root_dir)
    root_exists = root.exists()
    root_is_dir = root.is_dir()
    shard_dirs = _discover_recording_shard_dirs(root) if root_is_dir else []

    primitive_counts: Dict[str, int] = {name: 0 for name in ACTION_VOCAB_10}
    shard_reports: List[Dict[str, Any]] = []
    episode_reports: List[Dict[str, Any]] = []
    mixed_shard_directories: List[str] = []
    unreadable_shards: List[Dict[str, str]] = []
    seen_episode_sources: Dict[str, str] = {}
    duplicate_episode_ids: List[str] = []

    total_episodes = 0
    passing_episodes = 0
    failing_episodes = 0
    total_steps = 0
    passing_steps = 0

    manifests_found = 0
    manifests_with_cpu = 0
    manifests_without_cpu = 0
    manifests_invalid = 0
    reliable_cpu_records = 0
    unreliable_cpu_records = 0
    over_budget_records: List[Dict[str, Any]] = []
    invalid_cpu_records: List[Dict[str, Any]] = []
    all_cpu_vals: List[float] = []
    reliable_cpu_vals: List[float] = []

    for shard_dir in shard_dirs:
        cpu_info = _inspect_manifest_cpu_overhead(shard_dir, max_cpu_overhead_pct=eff_cpu_pct)
        if cpu_info["manifest_present"]:
            manifests_found += 1
            if not cpu_info["manifest_valid"]:
                manifests_invalid += 1
            elif cpu_info["cpu_metrics_present"]:
                manifests_with_cpu += 1
            else:
                manifests_without_cpu += 1
            reliable_cpu_records += int(cpu_info["reliable_records"])
            unreliable_cpu_records += int(cpu_info["unreliable_records"])
            over_budget_records.extend(cpu_info["over_budget_records"])
            invalid_cpu_records.extend(cpu_info["invalid_cpu_records"])
            for rec in cpu_info["records"]:
                val = float(rec["cpu_overhead_pct_total_capacity"])
                all_cpu_vals.append(val)
                if rec["cpu_metric_reliable"]:
                    reliable_cpu_vals.append(val)

        try:
            episodes = load_lerobot_v3_shards(shard_dir, decode_video_frames=False)
        except Exception as exc:
            err_msg = str(exc)
            unreadable_shards.append({"shard_dir": str(shard_dir), "error": err_msg})
            shard_reports.append({
                "path": str(shard_dir),
                "name": shard_dir.name,
                "status": "error",
                "load_error": err_msg,
                "mixed_pass_fail": False,
                "total_episodes": 0,
                "passing_episodes": 0,
                "failing_episodes": 0,
                "passing_episode_ids": [],
                "failing_episode_ids": [],
                "cpu_audit": {
                    "manifest_present": cpu_info["manifest_present"],
                    "manifest_valid": cpu_info["manifest_valid"],
                    "manifest_error": cpu_info["manifest_error"],
                    "cpu_metrics_present": cpu_info["cpu_metrics_present"],
                    "within_budget": cpu_info["within_budget"],
                    "max_cpu_overhead_pct_observed": cpu_info["max_cpu_overhead_pct_observed"],
                    "over_budget_records": cpu_info["over_budget_records"],
                },
            })
            continue

        shard_total = 0
        shard_pass = 0
        shard_fail = 0
        shard_pass_ids: List[str] = []
        shard_fail_ids: List[str] = []

        for ep_idx, ep in enumerate(episodes):
            ep_id = str(ep[0].episode_id) if ep else f"{shard_dir.name}::empty_{ep_idx}"
            if ep_id:
                if ep_id in seen_episode_sources and ep_id not in duplicate_episode_ids:
                    duplicate_episode_ids.append(ep_id)
                else:
                    seen_episode_sources.setdefault(ep_id, str(shard_dir))

            qa = QADoctor.validate_episode(
                ep,
                sync_target_ms=eff_sync_ms,
                max_p95_sync_error_ms=eff_sync_ms,
            )
            strict_sync_ok = (
                bool(qa.get("sync_within_5ms", False))
                if eff_sync_ms == 5.0
                else bool(qa.get("sync_within_target", False))
            )
            ep_passed = bool(qa.get("valid", False)) and bool(qa.get("sync_within_target", False)) and strict_sync_ok
            ep_issues = list(qa.get("issues", []))
            episode_primitive_counts = {name: 0 for name in ACTION_VOCAB_10}
            p95_val = float(qa.get("p95_sync_error_ms", 0.0))
            if not ep_passed and not ep_issues:
                ep_issues.append(
                    f"Episode P95 sync error {p95_val:.2f}ms is not strictly < {eff_sync_ms:.2f}ms"
                )

            step_count = len(ep)
            total_episodes += 1
            total_steps += step_count
            shard_total += 1

            if ep_passed:
                passing_episodes += 1
                passing_steps += step_count
                shard_pass += 1
                shard_pass_ids.append(ep_id)
                for step in ep:
                    act_kind = int(step.action_kind)
                    if 0 <= act_kind < len(ACTION_VOCAB_10):
                        episode_primitive_counts[ACTION_VOCAB_10[act_kind]] += 1
            else:
                failing_episodes += 1
                shard_fail += 1
                shard_fail_ids.append(ep_id)

            ep_cpu = cpu_info["by_episode_id"].get(ep_id)
            episode_reports.append({
                "shard_dir": str(shard_dir),
                "episode_id": ep_id,
                "step_count": step_count,
                "passed": ep_passed,
                "p95_sync_error_ms": round(p95_val, 4),
                "non_wait_p95_sync_error_ms": round(float(qa.get("non_wait_p95_sync_error_ms", 0.0)), 4),
                "frame_age_p95_ms": round(float(qa.get("frame_age_p95_ms", 0.0)), 4),
                "sync_within_5ms": bool(qa.get("sync_within_5ms", False)),
                "issues": ep_issues,
                "_primitive_counts": episode_primitive_counts,
                "cpu_overhead_pct_total_capacity": (
                    ep_cpu["cpu_overhead_pct_total_capacity"] if ep_cpu is not None else None
                ),
                "cpu_metric_reliable": ep_cpu["cpu_metric_reliable"] if ep_cpu is not None else None,
                "cpu_within_budget": ep_cpu["within_budget"] if ep_cpu is not None else None,
            })

        mixed = shard_pass > 0 and shard_fail > 0
        if mixed:
            mixed_shard_directories.append(str(shard_dir))
            shard_status = "mixed"
        elif shard_total == 0:
            shard_status = "empty"
        elif shard_fail == 0:
            shard_status = "all_passing"
        else:
            shard_status = "all_failing"

        shard_reports.append({
            "path": str(shard_dir),
            "name": shard_dir.name,
            "status": shard_status,
            "mixed_pass_fail": mixed,
            "total_episodes": shard_total,
            "passing_episodes": shard_pass,
            "failing_episodes": shard_fail,
            "passing_episode_ids": shard_pass_ids,
            "failing_episode_ids": shard_fail_ids,
            "cpu_audit": {
                "manifest_present": cpu_info["manifest_present"],
                "manifest_valid": cpu_info["manifest_valid"],
                "manifest_error": cpu_info["manifest_error"],
                "cpu_metrics_present": cpu_info["cpu_metrics_present"],
                "within_budget": cpu_info["within_budget"],
                "max_cpu_overhead_pct_observed": cpu_info["max_cpu_overhead_pct_observed"],
                "over_budget_records": cpu_info["over_budget_records"],
            },
        })

    # Duplicate IDs make source identity ambiguous. Quarantine every copy from
    # audit counts as well as export counts, so corpus totals cannot be inflated
    # by repeated shards.
    duplicate_id_set = set(duplicate_episode_ids)
    for ep_report in episode_reports:
        if ep_report["episode_id"] not in duplicate_id_set:
            if ep_report["passed"]:
                for name, count in ep_report.pop("_primitive_counts").items():
                    primitive_counts[name] += count
            else:
                ep_report.pop("_primitive_counts", None)
            continue
        if ep_report["passed"]:
            ep_report["passed"] = False
            ep_report["issues"].append("Duplicate episode_id across recording shards; all copies quarantined")
        ep_report.pop("_primitive_counts", None)

    passing_episodes = sum(bool(ep["passed"]) for ep in episode_reports)
    failing_episodes = total_episodes - passing_episodes
    passing_steps = sum(int(ep["step_count"]) for ep in episode_reports if ep["passed"])
    mixed_shard_directories.clear()
    for shard in shard_reports:
        shard_eps = [ep for ep in episode_reports if ep["shard_dir"] == shard["path"]]
        shard["passing_episode_ids"] = [ep["episode_id"] for ep in shard_eps if ep["passed"]]
        shard["failing_episode_ids"] = [ep["episode_id"] for ep in shard_eps if not ep["passed"]]
        shard["passing_episodes"] = len(shard["passing_episode_ids"])
        shard["failing_episodes"] = len(shard["failing_episode_ids"])
        shard["mixed_pass_fail"] = shard["passing_episodes"] > 0 and shard["failing_episodes"] > 0
        if shard["mixed_pass_fail"]:
            mixed_shard_directories.append(shard["path"])
        if shard["total_episodes"]:
            shard["status"] = "mixed" if shard["mixed_pass_fail"] else (
                "all_passing" if shard["failing_episodes"] == 0 else "all_failing"
            )

    missing_primitives = [name for name in ACTION_VOCAB_10 if primitive_counts[name] == 0]
    underrepresented_primitives = [
        name for name in ACTION_VOCAB_10 if 0 < primitive_counts[name] < eff_min_prim
    ]

    return {
        "root_dir": str(root),
        "root_exists": root_exists,
        "root_is_dir": root_is_dir,
        "decode_video_frames": False,
        "sync_target_ms": eff_sync_ms,
        "max_cpu_overhead_pct": eff_cpu_pct,
        "min_primitive_count": eff_min_prim,
        "shard_directories_scanned": len(shard_reports),
        "total_episodes": total_episodes,
        "passing_episodes": passing_episodes,
        "failing_episodes": failing_episodes,
        "total_steps": total_steps,
        "passing_steps": passing_steps,
        "has_passing_episodes": passing_episodes > 0,
        "mixed_shard_directories": mixed_shard_directories,
        "duplicate_episode_ids": duplicate_episode_ids,
        "corrupted_or_unreadable_shards": unreadable_shards,
        "primitive_counts": primitive_counts,
        "missing_primitives": missing_primitives,
        "underrepresented_primitives": underrepresented_primitives,
        "cpu_audit": {
            "manifests_found": manifests_found,
            "manifests_with_cpu_metrics": manifests_with_cpu,
            "manifests_without_cpu_metrics": manifests_without_cpu,
            "manifests_invalid": manifests_invalid,
            "reliable_records": reliable_cpu_records,
            "unreliable_records": unreliable_cpu_records,
            "over_budget_records": over_budget_records,
            "invalid_cpu_records": invalid_cpu_records,
            "within_budget": (
                len(over_budget_records) == 0
                and len(invalid_cpu_records) == 0
                and manifests_invalid == 0
            ),
            "max_cpu_overhead_pct_observed": round(max(all_cpu_vals), 4) if all_cpu_vals else None,
            "reliable_max_cpu_overhead_pct_observed": (
                round(max(reliable_cpu_vals), 4) if reliable_cpu_vals else None
            ),
        },
        "shard_directories": shard_reports,
        "episodes": episode_reports,
    }


def export_passing_lerobot_v3_corpus(
    corpus_root: Union[str, Path] = "runs/recordings",
    dest_dir: Union[str, Path] = "runs/golden_corpus_verified",
    *,
    sync_target_ms: float = 5.0,
    max_cpu_overhead_pct: float = 2.0,
    min_primitive_count: int = 10,
    target_golden_episodes: int = 500,
    episodes_per_file: int = 50,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Extracts strictly passing Gate 2 episodes into a clean unmixed destination directory.

    Leaves `corpus_root` untouched, loads video+parquet rows only from shards containing
    passing episodes, filters out duplicate/failing episodes, writes clean LeRobot v3 shards
    plus `manifest.json`, and re-audits `dest_dir` to prove 0 mixed shards / 0 failures.
    """
    import shutil

    src_root = Path(corpus_root)
    dst_root = Path(dest_dir)
    if src_root.resolve() == dst_root.resolve():
        raise ValueError("Destination corpus directory must differ from source corpus_root")
    if dst_root.exists() and any(dst_root.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Destination directory {dst_root} already exists and is non-empty; pass overwrite=True to replace it."
            )
        shutil.rmtree(dst_root)

    audit = audit_recording_corpus(
        src_root,
        sync_target_ms=sync_target_ms,
        max_cpu_overhead_pct=max_cpu_overhead_pct,
        min_primitive_count=min_primitive_count,
    )

    # An episode ID must identify exactly one source episode. If multiple
    # shards claim the same ID, neither copy has unambiguous provenance; do not
    # silently select whichever shard sorts first into the Golden corpus.
    duplicate_ids = {str(ep_id) for ep_id in audit.get("duplicate_episode_ids", [])}
    passing_by_shard: Dict[str, List[str]] = {}
    ep_meta_by_id: Dict[str, Dict[str, Any]] = {}
    for ep_rep in audit["episodes"]:
        if ep_rep["passed"]:
            ep_id = str(ep_rep["episode_id"])
            if ep_id in duplicate_ids:
                continue
            if ep_id not in ep_meta_by_id:
                ep_meta_by_id[ep_id] = ep_rep
                passing_by_shard.setdefault(str(ep_rep["shard_dir"]), []).append(ep_id)

    exported_episodes: List[List[LeRobotV3TrajectoryEpisode]] = []
    seen_exported_ids: Set[str] = set()
    for shard_str, target_ids in sorted(passing_by_shard.items()):
        target_set = set(target_ids)
        loaded_eps = load_lerobot_v3_shards(Path(shard_str), decode_video_frames=True)
        for ep in loaded_eps:
            if not ep:
                continue
            ep_id = str(ep[0].episode_id)
            if ep_id in target_set and ep_id not in seen_exported_ids:
                qa = QADoctor.validate_episode(
                    ep,
                    sync_target_ms=sync_target_ms,
                    max_p95_sync_error_ms=sync_target_ms,
                )
                if qa.get("valid") and (sync_target_ms != 5.0 or qa.get("sync_within_5ms")):
                    exported_episodes.append(ep)
                    seen_exported_ids.add(ep_id)

    if not exported_episodes:
        return {
            "source_root": str(src_root),
            "dest_dir": str(dst_root),
            "exported_episodes": 0,
            "exported_steps": 0,
            "target_golden_episodes": int(target_golden_episodes),
            "remaining_episodes_needed": int(target_golden_episodes),
            "source_audit": {
                "total_episodes": audit["total_episodes"],
                "passing_episodes": audit["passing_episodes"],
                "failing_episodes": audit["failing_episodes"],
                "duplicate_episode_ids": sorted(duplicate_ids),
            },
            "dest_audit": None,
        }

    shard_info = save_lerobot_v3_shards(
        exported_episodes,
        dst_root,
        episodes_per_file=episodes_per_file,
        video_mp4=True,
    )

    manifest_episodes: List[Dict[str, Any]] = []
    for ep in exported_episodes:
        ep_id = str(ep[0].episode_id)
        meta = ep_meta_by_id.get(ep_id, {})
        ep_rec: Dict[str, Any] = {
            "episode_id": ep_id,
            "step_count": len(ep),
            "p95_sync_error_ms": meta.get("p95_sync_error_ms"),
            "sync_within_5ms": bool(meta.get("sync_within_5ms", False)),
        }
        if meta.get("cpu_overhead_pct_total_capacity") is not None:
            ep_rec["cpu_overhead_pct_total_capacity"] = meta["cpu_overhead_pct_total_capacity"]
            ep_rec["cpu_metric_reliable"] = bool(meta.get("cpu_metric_reliable", False))
        manifest_episodes.append(ep_rec)

    (dst_root / "manifest.json").write_text(
        json.dumps(
            {
                "format": shard_info.get("format", "parquet+mp4"),
                "source_root": str(src_root),
                "episode_count": len(exported_episodes),
                "total_steps": sum(len(ep) for ep in exported_episodes),
                "episodes": manifest_episodes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    dest_audit = audit_recording_corpus(
        dst_root,
        sync_target_ms=sync_target_ms,
        max_cpu_overhead_pct=max_cpu_overhead_pct,
        min_primitive_count=min_primitive_count,
    )
    if dest_audit["failing_episodes"] > 0 or dest_audit["mixed_shard_directories"]:
        raise RuntimeError(
            f"Exported corpus verification failed in {dst_root}: "
            f"failing={dest_audit['failing_episodes']}, mixed={dest_audit['mixed_shard_directories']}"
        )

    return {
        "source_root": str(src_root),
        "dest_dir": str(dst_root),
        "exported_episodes": dest_audit["passing_episodes"],
        "exported_steps": dest_audit["passing_steps"],
        "target_golden_episodes": int(target_golden_episodes),
        "remaining_episodes_needed": max(0, int(target_golden_episodes) - int(dest_audit["passing_episodes"])),
        "source_audit": {
            "total_episodes": audit["total_episodes"],
            "passing_episodes": audit["passing_episodes"],
            "failing_episodes": audit["failing_episodes"],
            "duplicate_episode_ids": sorted(duplicate_ids),
        },
        "shard_info": shard_info,
        "dest_audit": {
            "passing_episodes": dest_audit["passing_episodes"],
            "failing_episodes": dest_audit["failing_episodes"],
            "mixed_shard_directories": dest_audit["mixed_shard_directories"],
            "primitive_counts": dest_audit["primitive_counts"],
            "missing_primitives": dest_audit["missing_primitives"],
            "underrepresented_primitives": dest_audit["underrepresented_primitives"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Zero-Lag Windows Native Recorder (Pure-RGB -> LeRobot v3)")
    parser.add_argument("--smoke-test", action="store_true", help="Run deterministic synthetic zero-lag recorder smoke check")
    parser.add_argument("--capture-benchmark", "--benchmark-capture", dest="capture_benchmark", action="store_true", help="Read-only native capture/CPU benchmark; no input, actions, or shards")
    parser.add_argument("--benchmark-duration", type=float, default=30.0, help="Read-only capture benchmark duration in seconds (default: 30)")
    parser.add_argument("--audit-corpus", action="store_true", help="Read-only dataset readiness audit across a recording root (no video decode, no writes)")
    parser.add_argument("--export-passing-corpus", action="store_true", help="Copy strictly passing episodes out of --corpus-root into a clean unmixed directory")
    parser.add_argument("--export-dest", type=str, default="runs/golden_corpus_verified", help="Destination shard directory for --export-passing-corpus")
    parser.add_argument("--overwrite", action="store_true", help="Allow --export-passing-corpus to replace an existing --export-dest")
    parser.add_argument("--corpus-root", type=str, default="runs/recordings", help="Recording root directory scanned by --audit-corpus (default: runs/recordings)")
    parser.add_argument("--min-primitive-count", type=int, default=10, help="Minimum passing-step count per primitive before --audit-corpus flags it as underrepresented (default: 10)")
    parser.add_argument("--max-cpu-overhead-pct", type=float, default=2.0, help="Maximum allowed manifest recorder CPU overhead percentage (default: 2.0)")
    parser.add_argument("--record", action="store_true", help="Start live Windows desktop Raw Input + pure-RGB capture session")
    parser.add_argument("--ready-beep", action="store_true", help="Signal when the first frame and Raw Input listener are ready")
    parser.add_argument("--task", type=str, default="Perform desktop task", help="Task instruction attached to recorded steps")
    parser.add_argument("--duration", type=float, default=15.0, help="Recording duration in seconds (Ctrl+Shift+F12 stops early)")
    parser.add_argument("--fps", type=float, default=240.0, help="Target screen verification polling FPS (default: 240; Gate 2 needs <5ms P95)")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "wgc", "dxgi", "gdi", "mss", "synthetic"])
    parser.add_argument("--output", type=str, default="runs/recordings/session_01", help="Output LeRobot v3 shard directory")
    parser.add_argument("--render-audit", action="store_true", help="Render spot-audit JPEG frames with click markers")
    parser.add_argument(
        "--minimize-terminal",
        action="store_true",
        help="Minimize the calling PowerShell/CMD window before first capture frame (Windows only). "
             "Prevents terminal text from appearing in recorded RGB frames. "
             "The window is restored (SW_RESTORE) after the session completes.",
    )
    args = parser.parse_args()

    if args.audit_corpus:
        has_corpus_root = any(
            arg == "--corpus-root" or arg.startswith("--corpus-root=")
            for arg in sys.argv[1:]
        )
        has_output_arg = any(
            arg == "--output" or arg.startswith("--output=")
            for arg in sys.argv[1:]
        )
        audit_root = (
            args.corpus_root
            if has_corpus_root or not has_output_arg
            else args.output
        )
        try:
            report = audit_recording_corpus(
                audit_root,
                sync_target_ms=5.0,
                max_cpu_overhead_pct=args.max_cpu_overhead_pct,
                min_primitive_count=args.min_primitive_count,
            )
        except ValueError as exc:
            parser.error(str(exc))

        print(
            f"PHASE2-CORPUS-AUDIT: root={report['root_dir']} | "
            f"shards={report['shard_directories_scanned']} | "
            f"episodes={report['total_episodes']} (pass={report['passing_episodes']}, fail={report['failing_episodes']}) | "
            f"passing_steps={report['passing_steps']} | "
            f"mixed_shards={len(report['mixed_shard_directories'])}"
        )
        if report["mixed_shard_directories"]:
            print(f"  Mixed pass/fail shard directories: {report['mixed_shard_directories']}")
        if report["corrupted_or_unreadable_shards"]:
            print(f"  Unreadable shard directories: {report['corrupted_or_unreadable_shards']}")
        if report["duplicate_episode_ids"]:
            print(f"  Duplicate episode IDs across shards: {report['duplicate_episode_ids']}")
        cpu = report["cpu_audit"]
        print(
            f"  Manifest CPU audit: manifests={cpu['manifests_found']}, "
            f"with_cpu={cpu['manifests_with_cpu_metrics']}, "
            f"invalid={cpu['manifests_invalid']}, "
            f"over_budget(>={report['max_cpu_overhead_pct']:.2f}%)={len(cpu['over_budget_records'])}, "
            f"reliable={cpu['reliable_records']}, unreliable={cpu['unreliable_records']}"
        )
        print(f"  10-primitive counts (passing episodes): {report['primitive_counts']}")
        print(f"  Missing primitives (0 steps): {report['missing_primitives']}")
        print(
            f"  Underrepresented primitives (<{report['min_primitive_count']} steps): "
            f"{report['underrepresented_primitives']}"
        )
        print("PHASE2-CORPUS-AUDIT-JSON: " + json.dumps(report, sort_keys=True))

        if report["passing_episodes"] <= 0:
            print(
                "[CORPUS-AUDIT-FAIL] Zero passing episodes meet the strict <5ms Gate 2 sync & validity checks.",
                file=sys.stderr,
            )
            raise SystemExit(2)
        return

    if args.export_passing_corpus:
        try:
            res = export_passing_lerobot_v3_corpus(
                corpus_root=args.corpus_root,
                dest_dir=args.export_dest,
                sync_target_ms=5.0,
                max_cpu_overhead_pct=args.max_cpu_overhead_pct,
                min_primitive_count=args.min_primitive_count,
                overwrite=bool(args.overwrite),
            )
        except (FileExistsError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))

        print(
            f"PHASE2-GOLDEN-EXPORT: src={res['source_root']} -> dest={res['dest_dir']} | "
            f"exported={res['exported_episodes']} ({res['exported_steps']} steps) | "
            f"remaining_for_500={res['remaining_episodes_needed']}"
        )
        print("PHASE2-GOLDEN-EXPORT-JSON: " + json.dumps(res, sort_keys=True))
        if res["exported_episodes"] <= 0:
            raise SystemExit(2)
        return

    if args.capture_benchmark:
        try:
            result = run_capture_only_benchmark(
                backend=args.backend,
                duration_s=args.benchmark_duration,
                target_fps=args.fps,
            )
        except (RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        print("PHASE2-CAPTURE-BENCHMARK: " + json.dumps(result, sort_keys=True))
        if (
            not result["cpu_metric_reliable"]
            or result["capture_samples"] == 0
            or result["capture_errors"]
            or result.get("invalid_sequence_samples", 0)
            or (
                result.get("fresh_frame_count") is not None
                and result.get("fresh_frame_count") <= 0
            )
        ):
            raise SystemExit(2)
        return

    if args.smoke_test:
        res = run_recorder_smoke_test(output_dir=args.output if "--output" in sys.argv else "runs/phase2_recorder_smoke")
        qa = res["qa_report"]
        print(
            f"PHASE2-RECORDER-SMOKE: pass_rate={qa['pass_rate']:.2f}, "
            f"capture_fps={res['capture_fps']:.1f}, "
            f"atomic_p95_sync_ms={res['atomic_p95_sync_ms']:.2f}ms, "
            f"p95_sync_error_ms={qa['p95_sync_error_ms']:.2f}ms, "
            f"cpu_overhead_pct_total_capacity={res['cpu_overhead_pct_total_capacity']:.3f}%, "
            f"cpu_window={res['cpu_measurement_window_s']:.3f}s "
            f"(reliable={res['cpu_metric_reliable']}), "
            f"raw_steps={res['raw_step_count']}, cleaned_steps={res['cleaned_step_count']}, "
            f"reloaded_steps={res['reloaded_steps']}"
        )
        if not _gate2_sync_passed(qa):
            print("PHASE2-RECORDER-SMOKE: FAIL (strict <5ms sync diagnostic not met)", file=sys.stderr)
            raise SystemExit(2)
        return

    if args.record:
        # Minimize before constructing the recorder: opening Windows.Graphics.Capture
        # can acquire its initial frame, so doing this afterward may contaminate Frame 0.
        _hwnd_to_restore: Optional[int] = None
        if args.minimize_terminal:
            try:
                _hwnd_to_restore = minimize_console_for_recording()
            except RuntimeError as exc:
                parser.error(str(exc))

        rec: Optional[ZeroLagWindowsRecorder] = None
        try:
            cfg = RecorderConfig(
                task_instruction=args.task,
                backend=args.backend,
                target_fps=args.fps,
            )
            rec = ZeroLagWindowsRecorder(cfg)
            if args.backend == "auto" and rec.backend_name == "synthetic":
                print(
                    "[CAPTURE-BACKEND-FAIL] No native Windows capture backend is available; "
                    "refusing to record a synthetic screen as a real desktop demo. "
                    "Install/fix WGC, DXGI, GDI, or MSS, or explicitly select --backend synthetic for diagnostics.",
                    file=sys.stderr,
                )
                raise SystemExit(2)
            print(
                f"Recording desktop ({rec.backend_name}) + Raw Input for {args.duration:.1f}s "
                f"(press Ctrl+Alt+X or Ctrl+Shift+F12 to stop early)..."
            )
            res = rec.record_session(
                duration_s=args.duration,
                output_dir=args.output,
                clean=True,
                render_audit=args.render_audit,
                ready_beep=args.ready_beep,
            )
            qa = res["qa_report"]
            print(
                f"Recording saved -> {args.output} | format={res['shard_info'].get('format', 'unknown')} | "
                f"backend={res['capture_backend']} | capture_fps={res['capture_fps']:.1f} | "
                f"raw_events={res['raw_events_received']} | cleaned_steps={res['cleaned_step_count']} | "
                f"pass_rate={qa['pass_rate']:.2f} | qa_p95_sync={qa['p95_sync_error_ms']:.2f}ms | "
                f"non_wait_p95={qa.get('non_wait_p95_sync_error_ms', 0.0):.2f}ms | "
                f"atomic_p95_sync={res['atomic_p95_sync_ms']:.2f}ms | "
                f"frame_age_p95={res.get('frame_age_p95_ms', 0.0):.2f}ms | "
                f"cpu_overhead_total_capacity={res.get('cpu_overhead_pct_total_capacity', float('nan')):.3f}% | "
                f"sync_under_25ms={qa.get('sync_within_25ms', False)} | "
                f"sync_under_5ms={qa.get('sync_within_5ms', False)}"
            )
            if not _gate2_sync_passed(qa):
                print(
                    "[GATE-2-FAIL] Episode saved for diagnosis, but must not be included "
                    "in the Golden training corpus unless sync P95 is below 5 ms.",
                    file=sys.stderr,
                )
                raise SystemExit(2)
        finally:
            try:
                if rec is not None:
                    rec.close()
            finally:
                # Restore even if recorder shutdown raises.
                if _hwnd_to_restore is not None:
                    restore_console_after_recording(_hwnd_to_restore)
        return

    parser.print_help()


def minimize_console_for_recording() -> int:
    """Minimize the calling Windows console or raise before recording starts."""
    if sys.platform != "win32":
        raise RuntimeError("--minimize-terminal requires a Windows console; recording was not started.")
    try:
        hwnd = int(ctypes.windll.kernel32.GetConsoleWindow())  # type: ignore[attr-defined]
        if not hwnd:
            raise RuntimeError("No console window handle is available; recording was not started.")
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE = 6
        time.sleep(0.25)  # Let the compositor apply the minimized state before Frame 0.
        if not user32.IsIconic(hwnd):
            raise RuntimeError("Console did not reach minimized state; recording was not started.")
        return hwnd
    except RuntimeError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Could not minimize the recording console; recording was not started: {exc}") from exc


def restore_console_after_recording(hwnd: int) -> None:
    """Restore a console hidden for recording; report failure instead of hiding it."""
    try:
        ctypes.windll.user32.ShowWindow(int(hwnd), 9)  # SW_RESTORE = 9  # type: ignore[attr-defined]
    except Exception as exc:  # noqa: BLE001
        print(f"[Recorder WARNING] Could not restore console window {hwnd}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
