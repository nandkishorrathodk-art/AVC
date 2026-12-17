"""AVCS Thin-Client Streaming Engine for Remote VLA Actuation.

Provides low-latency communication with the AVCS VLA model server:
1. Persistent WebSocket transport (/ws/act) with raw binary Turbo JPEG payloads.
2. Low-latency Turbo JPEG encoding (<15ms, <35KB).
3. Automatic HTTP POST (/act) fallback.
4. Telemetry tracking for capture, compression, network roundtrip, and server latency.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import math
import os
import queue
import threading
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from avcs.runtime.turbo_jpeg import encode_turbo_jpeg

try:
    import websocket
except ImportError:
    websocket = None

logger = logging.getLogger("avcs.runtime.vla_client")


class VLAClient:
    """Thin client for streaming desktop observations to the AVCS VLA cloud server."""

    def __init__(
        self,
        server_url: str = "http://localhost:8000",
        use_websocket: bool = True,
        jpeg_quality: int = 68,
        timeout_s: float = 15.0,
        api_key: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.use_websocket = use_websocket
        self.jpeg_quality = jpeg_quality
        self.timeout_s = timeout_s
        env_key = os.environ.get("AVCS_VLA_API_KEY") or os.environ.get("VLA_SERVER_API_KEY") or ""
        cleaned_key = api_key.strip() if isinstance(api_key, str) else env_key.strip()
        self.api_key: Optional[str] = cleaned_key or None
        self.session_id: Optional[str] = str(session_id).strip() if isinstance(session_id, str) and session_id.strip() else None
        self._ws: Optional[Any] = None
        self._ws_lock = threading.Lock()
        self._http_act_url = self._resolve_http_url()

    def _auth_headers(self) -> Dict[str, str]:
        if not self.api_key:
            return {}
        return {
            "X-API-Key": self.api_key,
            "Authorization": f"Bearer {self.api_key}",
        }

    @staticmethod
    def _strip_endpoint_suffixes(url: str) -> str:
        clean = url.rstrip("/")
        for suffix in ("/ws/act", "/act", "/ws"):
            if clean.endswith(suffix):
                clean = clean[:-len(suffix)].rstrip("/")
                break
        return clean

    def _resolve_ws_url(self, instruction: str = "", width: int = 1280, height: int = 800) -> str:
        base = self._strip_endpoint_suffixes(self.server_url)
        if base.startswith("http://"):
            ws_base = "ws://" + base[7:]
        elif base.startswith("https://"):
            ws_base = "wss://" + base[8:]
        elif base.startswith("ws://") or base.startswith("wss://"):
            ws_base = base
        else:
            ws_base = "ws://" + base

        ws_url = f"{ws_base}/ws/act"
        params = {"width": str(width), "height": str(height)}
        if instruction:
            params["instruction"] = instruction
        return f"{ws_url}?{urllib.parse.urlencode(params)}"

    def _resolve_http_url(self) -> str:
        base = self._strip_endpoint_suffixes(self.server_url)
        if base.startswith("ws://"):
            http_base = "http://" + base[5:]
        elif base.startswith("wss://"):
            http_base = "https://" + base[6:]
        elif base.startswith("http://") or base.startswith("https://"):
            http_base = base
        else:
            http_base = "http://" + base

        return f"{http_base}/act"

    def _ensure_ws_connected(self, instruction: str = "", width: int = 1280, height: int = 800) -> Any:
        if self._ws is not None:
            try:
                # Check connection status
                if hasattr(self._ws, "connected") and self._ws.connected:
                    return self._ws
            except Exception:
                self._close_unlocked()

        if websocket is None:
            raise RuntimeError("websocket-client package is required for WebSocket transport: pip install websocket-client")

        ws_url = self._resolve_ws_url(instruction, width, height)
        logger.info(f"Connecting persistent WebSocket to {ws_url}...")
        auth_headers = self._auth_headers()
        if auth_headers:
            ws_headers = [f"{k}: {v}" for k, v in auth_headers.items()]
            self._ws = websocket.create_connection(ws_url, timeout=self.timeout_s, header=ws_headers)
        else:
            self._ws = websocket.create_connection(ws_url, timeout=self.timeout_s)
        return self._ws

    def close(self) -> None:
        with self._ws_lock:
            self._close_unlocked()

    def start_video_stream(
        self,
        frame_provider: Any,
        instruction: str,
        *,
        capture_fps: float = 30.0,
        stream_fps: float = 8.0,
        max_action_age_ms: float = 500.0,
        metadata_capacity: int = 32,
    ) -> "ContinuousVLAFrameStream":
        """Start continuous RGB capture and framed WebSocket inference.

        The stream is remote-WebSocket only: it never silently falls back to
        turn-based HTTP. Predictions are returned with the exact decoded source
        frame and capture age so callers can reject stale actions.
        """
        if not self.use_websocket:
            raise RuntimeError("Continuous RGB frame streaming requires WebSocket transport")
        return ContinuousVLAFrameStream(
            client=self,
            frame_provider=frame_provider,
            instruction=instruction,
            capture_fps=capture_fps,
            stream_fps=stream_fps,
            max_action_age_ms=max_action_age_ms,
            metadata_capacity=metadata_capacity,
        )

    def _close_unlocked(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None

    def __enter__(self) -> "VLAClient":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def act(
        self,
        frame: Union[np.ndarray, Image.Image, bytes, bytearray, memoryview],
        instruction: str = "Perform a left click on the primary target",
        width: int = 1280,
        height: int = 800,
        seq: Optional[Union[int, str]] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Dispatches screen frame to VLA server and receives predicted action.

        Supports raw numpy arrays, PIL Images, or pre-compressed JPEG bytes/memoryview
        for zero-copy transmission.
        """
        # 1. Compress with low-latency Turbo JPEG (or zero-copy passthrough if already JPEG)
        t_enc_start = time.perf_counter()
        if isinstance(frame, (bytes, bytearray, memoryview)):
            b = bytes(frame)
            if len(b) >= 2 and b[0] == 0xFF and b[1] == 0xD8:
                jpeg_bytes = b
                t_enc_ms = 0.0
            else:
                jpeg_bytes = encode_turbo_jpeg(frame, quality=self.jpeg_quality)
                t_enc_ms = (time.perf_counter() - t_enc_start) * 1000.0
        else:
            jpeg_bytes = encode_turbo_jpeg(frame, quality=self.jpeg_quality)
            t_enc_ms = (time.perf_counter() - t_enc_start) * 1000.0

        eff_session = session_id if session_id is not None else self.session_id
        if self.use_websocket:
            try:
                return self._act_websocket(
                    jpeg_bytes,
                    instruction,
                    width,
                    height,
                    t_enc_ms,
                    seq=seq,
                    session_id=eff_session,
                )
            except Exception as exc:
                logger.warning(f"WebSocket execution failed ({exc}); falling back to HTTP /act...")
                self.close()

        return self._act_http(
            jpeg_bytes,
            instruction,
            width,
            height,
            t_enc_ms,
            seq=seq,
            session_id=eff_session,
        )

    def _act_websocket(
        self,
        jpeg_bytes: bytes,
        instruction: str,
        width: int,
        height: int,
        t_enc_ms: float,
        seq: Optional[Union[int, str]] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        # Build framed packet: [4-byte header_len] [header JSON] [jpeg binary]
        header_dict: Dict[str, Any] = {
            "instruction": instruction,
            "width": width,
            "height": height,
        }
        if seq is not None:
            header_dict["seq"] = seq
        if session_id:
            header_dict["session_id"] = session_id

        header_bytes = json.dumps(header_dict).encode("utf-8")
        packet = len(header_bytes).to_bytes(4, byteorder="big") + header_bytes + jpeg_bytes

        with self._ws_lock:
            ws = self._ensure_ws_connected(instruction, width, height)
            t_net_start = time.perf_counter()
            ws.send_binary(packet)
            raw_msg = ws.recv()
            t_roundtrip_ms = (time.perf_counter() - t_net_start) * 1000.0

        result = json.loads(raw_msg)
        if isinstance(result, dict) and result.get("error"):
            raise RuntimeError(f"VLA server error: {result['error']}")
        result["compression_ms"] = round(t_enc_ms, 2)
        result["roundtrip_ms"] = round(t_roundtrip_ms, 2)
        result["payload_bytes"] = len(jpeg_bytes)
        result["total_e2e_ms"] = round(t_enc_ms + t_roundtrip_ms, 2)
        if seq is not None and "seq" not in result:
            result["seq"] = seq
        return result

    def _act_http(
        self,
        jpeg_bytes: bytes,
        instruction: str,
        width: int,
        height: int,
        t_enc_ms: float,
        seq: Optional[Union[int, str]] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        b64_str = base64.b64encode(jpeg_bytes).decode("utf-8")
        payload_dict: Dict[str, Any] = {
            "instruction": instruction,
            "image_base64": b64_str,
            "width": width,
            "height": height,
        }
        if seq is not None:
            payload_dict["seq"] = seq
        if session_id:
            payload_dict["session_id"] = session_id

        payload = json.dumps(payload_dict).encode("utf-8")

        http_url = self._resolve_http_url()
        http_headers = {"Content-Type": "application/json", **self._auth_headers()}
        req = urllib.request.Request(
            http_url,
            data=payload,
            headers=http_headers,
        )

        t_net_start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            result = json.loads(resp.read().decode("utf-8"))
        t_roundtrip_ms = (time.perf_counter() - t_net_start) * 1000.0

        result["compression_ms"] = round(t_enc_ms, 2)
        result["roundtrip_ms"] = round(t_roundtrip_ms, 2)
        result["payload_bytes"] = len(jpeg_bytes)
        result["total_e2e_ms"] = round(t_enc_ms + t_roundtrip_ms, 2)
        if seq is not None and "seq" not in result:
            result["seq"] = seq
        return result


class ContinuousVLAFrameStream:
    """Bounded latest-frame capture/sender with sequence-matched VLA results.

    Capture runs independently from inference. Under load, unsent captures are
    coalesced to the newest frame, and the server's own single-slot queue also
    replaces stale unconsumed frames. JPEG bytes are retained briefly so a
    response can be paired with the exact image used by the policy without
    keeping a full-resolution raw-frame history in memory. Capture timestamps
    mark the local monotonic time after the capture provider returns; they are
    not OS presentation timestamps.
    """

    def __init__(
        self,
        *,
        client: VLAClient,
        frame_provider: Any,
        instruction: str,
        capture_fps: float,
        stream_fps: float,
        max_action_age_ms: float,
        metadata_capacity: int,
    ) -> None:
        if not callable(frame_provider):
            raise TypeError("frame_provider must be callable and return an RGB NumPy frame")
        rates = (float(capture_fps), float(stream_fps), float(max_action_age_ms))
        if not all(math.isfinite(rate) and rate > 0 for rate in rates):
            raise ValueError("capture_fps, stream_fps, and max_action_age_ms must be finite and positive")
        if metadata_capacity < 2:
            raise ValueError("metadata_capacity must be at least 2")
        if websocket is None:
            raise RuntimeError("websocket-client package is required for continuous frame streaming")

        self.client = client
        self.frame_provider = frame_provider
        self.instruction = str(instruction)
        self.capture_fps = float(capture_fps)
        self.stream_fps = float(stream_fps)
        self.max_action_age_ms = float(max_action_age_ms)
        self.metadata_capacity = int(metadata_capacity)
        self._stop = threading.Event()
        self._capture_wakeup = threading.Event()
        self._latest_lock = threading.Lock()
        self._latest_capture: Optional[Tuple[int, np.ndarray, float]] = None
        self._sequence = 0
        self._last_sent_sequence = 0
        self._metadata_lock = threading.Lock()
        self._metadata: Dict[int, Tuple[bytes, float, int, int]] = {}
        self._result_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=1)
        self._stats_lock = threading.Lock()
        self._stats = {
            "frames_captured": 0,
            "frames_sent": 0,
            "frames_coalesced_before_send": 0,
            "responses_matched": 0,
            "responses_unmatched": 0,
            "results_coalesced_before_consume": 0,
            "predictions_fresh_at_decision": 0,
            "predictions_stale_at_decision": 0,
        }
        self._frame_age_samples_ms: List[float] = []
        self._error: Optional[BaseException] = None
        self._error_lock = threading.Lock()
        self._ws: Optional[Any] = None
        self._send_lock = threading.Lock()
        self._threads: List[threading.Thread] = []

        ws_url = client._resolve_ws_url(self.instruction)
        auth_headers = client._auth_headers()
        if auth_headers:
            ws_headers = [f"{key}: {value}" for key, value in auth_headers.items()]
            self._ws = websocket.create_connection(
                ws_url,
                timeout=client.timeout_s,
                header=ws_headers,
            )
        else:
            self._ws = websocket.create_connection(ws_url, timeout=client.timeout_s)
        self._ws.settimeout(0.5)

        for name, target in (
            ("avcs-rgb-capture", self._capture_loop),
            ("avcs-rgb-sender", self._sender_loop),
            ("avcs-vla-receiver", self._receiver_loop),
        ):
            thread = threading.Thread(target=target, name=name, daemon=True)
            self._threads.append(thread)
            thread.start()

    @property
    def error(self) -> Optional[BaseException]:
        with self._error_lock:
            return self._error

    @property
    def stats(self) -> Dict[str, Any]:
        with self._stats_lock:
            result: Dict[str, Any] = dict(self._stats)
            age_samples = sorted(self._frame_age_samples_ms)
        if age_samples:
            result["frame_age_p50_ms"] = round(age_samples[int(round((len(age_samples) - 1) * 0.50))], 2)
            result["frame_age_p95_ms"] = round(age_samples[int(round((len(age_samples) - 1) * 0.95))], 2)
        else:
            result["frame_age_p50_ms"] = None
            result["frame_age_p95_ms"] = None
        return result

    def record_action_freshness(self, frame_age_ms: float) -> None:
        """Record age at the policy decision boundary for stream telemetry."""
        age = max(0.0, float(frame_age_ms))
        with self._stats_lock:
            self._frame_age_samples_ms.append(age)
            if len(self._frame_age_samples_ms) > 512:
                del self._frame_age_samples_ms[:-512]
            bucket = (
                "predictions_fresh_at_decision"
                if age <= self.max_action_age_ms
                else "predictions_stale_at_decision"
            )
            self._stats[bucket] += 1

    def _set_error(self, exc: BaseException) -> None:
        with self._error_lock:
            if self._error is None:
                self._error = exc
        self._stop.set()
        self._capture_wakeup.set()

    def _capture_loop(self) -> None:
        interval = 1.0 / self.capture_fps
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                frame = np.asarray(self.frame_provider())
                if frame.ndim != 3 or frame.shape[2] not in (3, 4) or frame.size == 0:
                    raise ValueError(f"frame_provider returned invalid RGB frame shape {frame.shape}")
                if frame.shape[2] == 4:
                    frame = frame[:, :, :3]
                frame = np.ascontiguousarray(frame[:, :, :3], dtype=np.uint8)
                with self._latest_lock:
                    self._sequence += 1
                    self._latest_capture = (self._sequence, frame, time.monotonic())
                with self._stats_lock:
                    self._stats["frames_captured"] += 1
                self._capture_wakeup.set()
            except Exception as exc:
                self._set_error(exc)
                return
            self._stop.wait(max(0.0, interval - (time.monotonic() - started)))

    def _sender_loop(self) -> None:
        interval = 1.0 / self.stream_fps
        while not self._stop.is_set():
            started = time.monotonic()
            with self._latest_lock:
                captured = self._latest_capture
            if captured is None or captured[0] == self._last_sent_sequence:
                self._capture_wakeup.wait(interval)
                self._capture_wakeup.clear()
                continue

            seq, frame, captured_at = captured
            try:
                height, width = frame.shape[:2]
                jpeg = encode_turbo_jpeg(frame, quality=self.client.jpeg_quality)
                header = json.dumps({
                    "instruction": self.instruction,
                    "width": int(width),
                    "height": int(height),
                    "seq": int(seq),
                    "session_id": self.client.session_id,
                    "capture_monotonic": captured_at,
                }).encode("utf-8")
                packet = len(header).to_bytes(4, byteorder="big") + header + jpeg
                with self._metadata_lock:
                    self._metadata[seq] = (jpeg, captured_at, int(width), int(height))
                    while len(self._metadata) > self.metadata_capacity:
                        oldest = min(self._metadata)
                        self._metadata.pop(oldest, None)
                with self._send_lock:
                    if self._ws is None:
                        break
                    self._ws.send_binary(packet)
                with self._stats_lock:
                    self._stats["frames_sent"] += 1
                    self._stats["frames_coalesced_before_send"] += max(0, seq - self._last_sent_sequence - 1)
                self._last_sent_sequence = seq
            except Exception as exc:
                self._set_error(exc)
                return
            self._stop.wait(max(0.0, interval - (time.monotonic() - started)))

    def _receiver_loop(self) -> None:
        while not self._stop.is_set():
            try:
                if self._ws is None:
                    return
                raw_message = self._ws.recv()
                if not raw_message:
                    continue
                response = json.loads(raw_message)
                if not isinstance(response, dict):
                    continue
                try:
                    seq = int(response.get("seq"))
                except (TypeError, ValueError):
                    continue
                with self._metadata_lock:
                    metadata = self._metadata.pop(seq, None)
                if metadata is None:
                    # The source frame was evicted or the response is malformed;
                    # never let an unpaired action reach the capability gate.
                    with self._stats_lock:
                        self._stats["responses_unmatched"] += 1
                    continue
                with self._stats_lock:
                    self._stats["responses_matched"] += 1
                jpeg, captured_at, width, height = metadata
                with Image.open(io.BytesIO(jpeg)) as image:
                    source_frame = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
                age_ms = max(0.0, (time.monotonic() - captured_at) * 1000.0)
                response["client_frame_seq"] = seq
                response["client_frame_age_ms"] = age_ms
                response["client_max_action_age_ms"] = self.max_action_age_ms
                response["client_frame_width"] = width
                response["client_frame_height"] = height
                item = {
                    "response": response,
                    "frame": source_frame,
                    "capture_monotonic": captured_at,
                    "frame_age_ms": age_ms,
                    "seq": seq,
                }
                try:
                    self._result_queue.put_nowait(item)
                except queue.Full:
                    try:
                        self._result_queue.get_nowait()
                    except queue.Empty:
                        pass
                    with self._stats_lock:
                        self._stats["results_coalesced_before_consume"] += 1
                    self._result_queue.put_nowait(item)
            except Exception as exc:
                if self._stop.is_set():
                    return
                if websocket is not None and isinstance(exc, websocket.WebSocketTimeoutException):
                    continue
                if isinstance(exc, TimeoutError):
                    continue
                self._set_error(exc)
                return

    def next_result(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Return the newest sequence-matched prediction or raise on stream failure."""
        try:
            result = self._result_queue.get(timeout=timeout)
        except queue.Empty as exc:
            error = self.error
            if error is not None:
                raise RuntimeError(f"Continuous VLA frame stream failed: {error}") from error
            raise TimeoutError("Timed out waiting for a continuous VLA frame result") from exc
        error = self.error
        if error is not None:
            raise RuntimeError(f"Continuous VLA frame stream failed: {error}") from error
        return result

    def stop(self) -> None:
        self._stop.set()
        self._capture_wakeup.set()
        with self._send_lock:
            ws = self._ws
            self._ws = None
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass
        for thread in self._threads:
            if thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=2.0)

    def __enter__(self) -> "ContinuousVLAFrameStream":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
