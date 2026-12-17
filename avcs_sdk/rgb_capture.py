"""Model-free RGB capture for the active single-policy VLA path."""
from __future__ import annotations

import ctypes
import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class DesktopGeometry:
    left: int
    top: int
    width: int
    height: int

    def to_screen(self, nx: float, ny: float) -> Tuple[int, int]:
        return (
            int(self.left + float(nx) * self.width),
            int(self.top + float(ny) * self.height),
        )


@dataclass(frozen=True)
class RGBFrame:
    raw_frame: np.ndarray
    latency_ms: float


class PureRGBFrameCapture:
    """Capture RGB pixels without importing or running a perception model.

    Live capture fails closed if MSS cannot open or read the desktop. An
    explicit fixture frame is allowed for dry-run evaluation.
    """

    def __init__(self, fixture_frame: Optional[np.ndarray] = None) -> None:
        self._fixture_frame = self._validate_frame(fixture_frame) if fixture_frame is not None else None
        self._sct = None
        self._capture_lock = threading.Lock()
        if self._fixture_frame is not None:
            h, w = self._fixture_frame.shape[:2]
            self.geometry = DesktopGeometry(0, 0, w, h)
            return

        if sys.platform == "win32":
            desktop = None
            try:
                user32 = ctypes.windll.user32
                desktop = user32.OpenInputDesktop(0, False, 0x01FF)
                if desktop:
                    user32.SetThreadDesktop(desktop)
            except Exception:
                pass
            finally:
                if desktop:
                    try:
                        ctypes.windll.user32.CloseDesktop(desktop)
                    except Exception:
                        pass

        try:
            import mss

            factory = getattr(mss, "MSS", None) or mss.mss
            self._sct = factory()
        except Exception as exc:
            raise RuntimeError("Pure-RGB desktop capture requires a working MSS installation") from exc

        monitors = getattr(self._sct, "monitors", None) or []
        if len(monitors) < 2:
            self.close()
            raise RuntimeError("MSS did not report a capturable primary desktop monitor")
        monitor = monitors[1]
        self.geometry = DesktopGeometry(
            left=int(monitor.get("left", 0)),
            top=int(monitor.get("top", 0)),
            width=int(monitor.get("width", 0)),
            height=int(monitor.get("height", 0)),
        )
        if self.geometry.width <= 0 or self.geometry.height <= 0:
            self.close()
            raise RuntimeError("MSS reported invalid primary monitor dimensions")

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> np.ndarray:
        array = np.asarray(frame, dtype=np.uint8)
        if array.ndim != 3 or array.shape[2] not in (3, 4):
            raise ValueError(f"Expected HxWx3/4 fixture image, got {array.shape}")
        if array.shape[2] == 4:
            array = array[:, :, :3]
        return np.ascontiguousarray(array)

    @property
    def capture_is_live(self) -> bool:
        return self._fixture_frame is None and self._sct is not None

    def grab_screen(self) -> np.ndarray:
        if self._fixture_frame is not None:
            return self._fixture_frame.copy()
        if self._sct is None:
            raise RuntimeError("Desktop capture is closed")
        monitor = self._sct.monitors[1]
        try:
            with self._capture_lock:
                if self._sct is None:
                    raise RuntimeError("Desktop capture is closed")
                shot = np.asarray(self._sct.grab(monitor))
        except Exception as exc:
            raise RuntimeError("MSS failed to capture the desktop; refusing synthetic-frame fallback") from exc
        if shot.ndim != 3 or shot.shape[-1] < 3:
            raise RuntimeError(f"MSS returned an invalid desktop frame shape: {shot.shape}")
        return np.ascontiguousarray(shot[:, :, 2::-1])

    def step(self) -> RGBFrame:
        started = time.perf_counter()
        frame = self.grab_screen()
        return RGBFrame(frame, round((time.perf_counter() - started) * 1000.0, 2))

    def close(self) -> None:
        if self._sct is not None:
            with self._capture_lock:
                capture = self._sct
                self._sct = None
            close = getattr(capture, "close", None)
            if callable(close):
                close()
