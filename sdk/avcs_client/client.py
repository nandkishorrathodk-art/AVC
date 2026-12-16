"""Standalone Pure-RGB HTTP client for the AVCS VLA server.

Designed to live outside the core model repository so client applications
never require PyTorch, HuggingFace Transformers, model weights, DOM, OCR, or
accessibility-tree dependencies.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image

from .contracts import (
    ClientAuthorizationDecision,
    ClientCapabilityPolicy,
    RemoteVLAPrediction,
    ServerConnectionError,
    canonicalize_action,
)

TransportCallable = Callable[[str, str, Optional[Dict[str, Any]], float], Dict[str, Any]]


def encode_rgb_jpeg_base64(frame: Union[np.ndarray, Image.Image], *, jpeg_quality: int = 75) -> Tuple[str, int, int]:
    """Convert an RGB image or ndarray into base64 JPEG plus (width, height)."""
    if isinstance(frame, Image.Image):
        img = frame.convert("RGB")
        w, h = img.size
    else:
        arr = np.asarray(frame, dtype=np.uint8)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] > 3:
            arr = arr[:, :, :3]
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB frame, got shape {arr.shape}")
        h, w = int(arr.shape[0]), int(arr.shape[1])
        img = Image.fromarray(np.ascontiguousarray(arr), mode="RGB")

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(jpeg_quality))
    return base64.b64encode(buf.getvalue()).decode("ascii"), int(w), int(h)


def _coerce_pixel_pair(value: Any) -> Optional[Tuple[int, int]]:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (int(round(x)), int(round(y)))


class RemoteVLAClient:
    """Thin HTTP client for ``avcs.runtime.vla_server`` with fail-closed local policy."""

    def __init__(
        self,
        server_url: str = "http://127.0.0.1:8000",
        *,
        policy: Optional[ClientCapabilityPolicy] = None,
        jpeg_quality: int = 75,
        timeout_s: float = 15.0,
        api_key: Optional[str] = None,
        transport: Optional[TransportCallable] = None,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.policy = policy if policy is not None else ClientCapabilityPolicy()
        self.jpeg_quality = int(jpeg_quality)
        self.timeout_s = float(timeout_s)
        env_key = os.environ.get("AVCS_VLA_API_KEY") or os.environ.get("VLA_SERVER_API_KEY") or ""
        cleaned_key = api_key.strip() if isinstance(api_key, str) else env_key.strip()
        self.api_key: Optional[str] = cleaned_key or None
        self._transport = transport
        self._seq = 0

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if self._transport is not None:
            data = self._transport(method, path, payload, self.timeout_s)
            if not isinstance(data, dict):
                raise ServerConnectionError(f"Expected JSON object from {path}, got {type(data).__name__}")
            return data

        url = f"{self.server_url}{path}"
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
            headers["Authorization"] = f"Bearer {self.api_key}"
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            raise ServerConnectionError(f"HTTP {exc.code} from {url}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise ServerConnectionError(f"Failed calling {url}: {exc}") from exc

        if not isinstance(parsed, dict):
            raise ServerConnectionError(f"Expected JSON object from {url}, got {type(parsed).__name__}")
        return parsed

    def health(self) -> Dict[str, Any]:
        """Query the remote VLA server `/health` endpoint."""
        return self._request_json("GET", "/health")

    def predict(
        self,
        frame_rgb: Union[np.ndarray, Image.Image],
        instruction: str,
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> RemoteVLAPrediction:
        """Encode one RGB screenshot, POST `/act`, and return normalized prediction."""
        if not instruction or not instruction.strip():
            raise ValueError("instruction cannot be empty")
        image_b64, img_w, img_h = encode_rgb_jpeg_base64(frame_rgb, jpeg_quality=self.jpeg_quality)
        req_w = int(width or img_w)
        req_h = int(height or img_h)
        if req_w <= 0 or req_h <= 0:
            raise ValueError("width and height must be positive")

        self._seq += 1
        seq = self._seq
        t0 = time.perf_counter()
        resp = self._request_json(
            "POST",
            "/act",
            {
                "instruction": instruction,
                "image_base64": image_b64,
                "width": req_w,
                "height": req_h,
                "seq": seq,
            },
        )
        roundtrip_ms = (time.perf_counter() - t0) * 1000.0

        coord_px = _coerce_pixel_pair(resp.get("coordinate"))
        norm_xy: Optional[Tuple[float, float]] = None
        if coord_px is not None:
            nx = coord_px[0] / float(req_w)
            ny = coord_px[1] / float(req_h)
            if math.isfinite(nx) and math.isfinite(ny):
                norm_xy = (nx, ny)

        raw_peak = resp.get("peak_probability", 0.0)
        try:
            peak = float(raw_peak) if raw_peak is not None else 0.0
        except (TypeError, ValueError):
            peak = 0.0

        raw_keys = resp.get("keys") or ()
        keys = tuple(str(k) for k in raw_keys if str(k).strip()) if isinstance(raw_keys, (list, tuple)) else ()

        return RemoteVLAPrediction(
            action=canonicalize_action(str(resp.get("action") or "wait")),
            instruction=instruction,
            width=req_w,
            height=req_h,
            coordinate_px=coord_px,
            normalized_xy=norm_xy,
            start_coordinate_px=_coerce_pixel_pair(resp.get("start_coordinate")),
            end_coordinate_px=_coerce_pixel_pair(resp.get("end_coordinate")),
            keys=keys,
            text_payload=resp.get("text_payload"),
            scroll_delta=_coerce_pixel_pair(resp.get("scroll_delta")),
            peak_probability=peak,
            server_authorized=resp.get("authorized"),
            latency_ms=float(resp.get("latency_ms", 0.0) or 0.0),
            total_server_ms=float(resp.get("total_server_ms", 0.0) or 0.0),
            roundtrip_ms=round(roundtrip_ms, 2),
            seq=resp.get("seq", seq),
        )

    def authorize_prediction(
        self,
        prediction: RemoteVLAPrediction,
        *,
        frame_rgb: Optional[np.ndarray] = None,
    ) -> ClientAuthorizationDecision:
        """Apply fail-closed client capability policy to a server prediction."""
        return self.policy.authorize(prediction, frame_rgb=frame_rgb)

    def step(
        self,
        frame_rgb: np.ndarray,
        instruction: str,
    ) -> Tuple[RemoteVLAPrediction, ClientAuthorizationDecision]:
        """Single Pure-RGB client cycle: predict remotely -> fail-closed authorize locally."""
        prediction = self.predict(frame_rgb, instruction)
        decision = self.authorize_prediction(prediction, frame_rgb=frame_rgb)
        return prediction, decision
