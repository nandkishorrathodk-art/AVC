"""AVCS Thin-Client Streaming Engine for Remote VLA Actuation.

Provides low-latency communication with the AVCS VLA model server:
1. Persistent WebSocket transport (/ws/act) with raw binary Turbo JPEG payloads.
2. Native-resolution JPEG encoding with an optional simplejpeg fast path.
3. Automatic HTTP POST (/act) fallback.
4. Telemetry tracking for capture, compression, network roundtrip, and server latency.
"""
from __future__ import annotations

import base64
import json
import logging
import math
import os
import queue
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from avcs.protocol.motor_context import MotorContext
from avcs.runtime.turbo_jpeg import decode_turbo_jpeg_to_numpy, encode_turbo_jpeg

try:
    import websocket
except ImportError:
    websocket = None

logger = logging.getLogger("avcs.runtime.vla_client")


class _ServerReturnedError(RuntimeError):
    """Raised when the VLA server returned a valid JSON error (do not replay via HTTP)."""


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
        for suffix in ("/ws/stream", "/ws/act", "/act", "/ws"):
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

    def _resolve_h264_ws_url(self, instruction: str = "", width: int = 1280, height: int = 800) -> str:
        base = self._strip_endpoint_suffixes(self.server_url)
        if base.endswith("/ws/stream"):
            base = base[: -len("/ws/stream")].rstrip("/")
        if base.startswith("http://"):
            ws_base = "ws://" + base[7:]
        elif base.startswith("https://"):
            ws_base = "wss://" + base[8:]
        elif base.startswith("ws://") or base.startswith("wss://"):
            ws_base = base
        else:
            ws_base = "ws://" + base
        params = {"width": str(width), "height": str(height)}
        if instruction:
            params["instruction"] = instruction
        return f"{ws_base}/ws/stream?{urllib.parse.urlencode(params)}"

    def start_video_stream(
        self,
        frame_provider: Any,
        instruction: str,
        *,
        capture_fps: float = 30.0,
        stream_fps: float = 8.0,
        max_action_age_ms: float = 500.0,
        metadata_capacity: int = 32,
        track_motor_context: bool = False,
        sync_actions: bool = False,
        stream_codec: str = "h264rgb",
        h264_crf: Optional[int] = None,
        h264_gop_size: int = 60,
    ) -> "ContinuousVLAFrameStream":
        """Start continuous RGB capture and streamed WebSocket inference.

        Defaults to ``stream_codec="h264rgb"`` (PyAV ``libx264rgb`` 4:4:4 over
        ``/ws/stream``) for crisp UI text and lower bandwidth than Turbo JPEG;
        ``"h264"`` selects ``libx264`` (yuv420p) and ``"jpeg"`` keeps the legacy
        ``/ws/act`` Turbo JPEG path. Never silently falls back to HTTP or JPEG.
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
            track_motor_context=track_motor_context,
            sync_actions=sync_actions,
            stream_codec=stream_codec,
            h264_crf=h264_crf,
            h264_gop_size=h264_gop_size,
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
            except _ServerReturnedError:
                raise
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
            raise _ServerReturnedError(f"VLA server error: {result['error']}")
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
    mark the local monotonic time before the capture provider starts; they are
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
        track_motor_context: bool = False,
        sync_actions: bool = False,
        stream_codec: str = "h264rgb",
        h264_crf: Optional[int] = None,
        h264_gop_size: int = 60,
    ) -> None:
        if not callable(frame_provider):
            raise TypeError("frame_provider must be callable and return an RGB NumPy frame")
        rates = (float(capture_fps), float(stream_fps), float(max_action_age_ms))
        if not all(math.isfinite(rate) and rate > 0 for rate in rates):
            raise ValueError("capture_fps, stream_fps, and max_action_age_ms must be finite and positive")
        if metadata_capacity < 2:
            raise ValueError("metadata_capacity must be at least 2")
        if sync_actions and not track_motor_context:
            raise ValueError("sync_actions requires motor context tracking")
        if websocket is None:
            raise RuntimeError("websocket-client package is required for continuous frame streaming")
        codec_norm = str(stream_codec or "h264rgb").strip().lower()
        if codec_norm not in ("h264rgb", "h264", "jpeg"):
            raise ValueError(f"Unsupported stream_codec={stream_codec!r} (expected 'h264rgb', 'h264', or 'jpeg')")

        self.client = client
        self.frame_provider = frame_provider
        self.instruction = str(instruction)
        self.capture_fps = float(capture_fps)
        self.stream_fps = float(stream_fps)
        self.max_action_age_ms = float(max_action_age_ms)
        self.metadata_capacity = int(metadata_capacity)
        self.stream_codec = codec_norm
        self._is_h264 = codec_norm in ("h264rgb", "h264")
        self._h264_codec_name = "libx264rgb" if codec_norm == "h264rgb" else "libx264"
        self._h264_crf = h264_crf
        self._h264_gop_size = max(1, int(h264_gop_size))
        self._h264_encoder: Optional[Any] = None
        self._h264_wire_seq = 0
        self._force_idr = threading.Event()
        self._force_idr.set()
        if self._is_h264:
            # Fail fast if PyAV is absent instead of silently falling back to JPEG.
            from avcs.runtime.video_stream import H264StreamEncoder, pack_h264_packet  # noqa: F401
            self._h264_cls = H264StreamEncoder
            self._pack_h264 = pack_h264_packet
        else:
            self._h264_cls = None
            self._pack_h264 = None
        self._stop = threading.Event()
        self._capture_wakeup = threading.Event()
        self._capture_now = threading.Event()
        self._send_now = threading.Event()
        self._latest_lock = threading.Lock()
        self._motor_context = MotorContext(resolved_seq=0 if sync_actions else None) if track_motor_context else None
        self._pending_decision: Optional[Tuple[int, float]] = None
        self._last_motor_completion = 0.0
        self._latest_capture: Optional[Tuple[int, np.ndarray, float, Optional[MotorContext]]] = None
        self._sequence = 0
        self._last_sent_sequence = 0
        self._cancelled_through_seq = 0
        self._metadata_lock = threading.Lock()
        self._metadata: Dict[int, Tuple[Any, float, int, int, Optional[MotorContext]]] = {}
        self._metadata_cap = self.metadata_capacity
        self._result_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=1)
        self._stats_lock = threading.Lock()
        self._stats = {
            "frames_captured": 0,
            "frames_sent": 0,
            "frames_coalesced_before_send": 0,
            "responses_matched": 0,
            "responses_unmatched": 0,
            "responses_before_motor_completion": 0,
            "results_coalesced_before_consume": 0,
            "predictions_fresh_at_decision": 0,
            "predictions_stale_at_decision": 0,
            "server_skipped_during_action": 0,
            "actions_completed": 0,
            "proposals_skipped": 0,
            "pli_requests_received": 0,
            "barge_in_cancels": 0,
            "responses_cancelled": 0,
        }
        self._frame_age_samples_ms: List[float] = []
        self._completion_samples_ms: List[float] = []
        self._error: Optional[BaseException] = None
        self._error_lock = threading.Lock()
        self._ws: Optional[Any] = None
        self._send_lock = threading.Lock()
        self._threads: List[threading.Thread] = []

        ws_url = (
            client._resolve_h264_ws_url(self.instruction)
            if self._is_h264
            else client._resolve_ws_url(self.instruction)
        )
        auth_headers = client._auth_headers()
        try:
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
        except Exception:
            self.stop()
            raise

    @property
    def error(self) -> Optional[BaseException]:
        with self._error_lock:
            return self._error

    @property
    def stats(self) -> Dict[str, Any]:
        with self._stats_lock:
            result: Dict[str, Any] = dict(self._stats)
            age_samples = sorted(self._frame_age_samples_ms)
            completions = sorted(self._completion_samples_ms)
        for pct in (50, 95):
            result[f"capture_to_completion_p{pct}_ms"] = (
                round(completions[math.ceil(len(completions) * pct / 100) - 1], 2) if completions else None
            )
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
        self._capture_now.set()
        self._send_now.set()

    def _resume_after_decision(self) -> None:
        """Called with _latest_lock held. Interrupt both periodic timers."""
        self._pending_decision = None
        self._latest_capture = None
        self._capture_now.set()
        self._send_now.set()

    def record_motor_completion(
        self, seq: int, action: Optional[str], cursor_xy: Optional[Tuple[float, float]] = None,
    ) -> float:
        """Publish successful local injection. Keyboard actions retain the last commanded cursor."""
        with self._latest_lock:
            previous = self._motor_context
            if previous is None:
                raise RuntimeError("motor context tracking is disabled")
            if type(seq) is not int or not previous.seq < seq <= self._sequence:
                raise ValueError("motor completion must refer to a newer captured sequence")
            pending = self._pending_decision
            if previous.resolved_seq is not None and (pending is None or pending[0] != seq):
                raise ValueError("motor completion does not match the delivered decision")
            self._motor_context = MotorContext(
                seq, action, previous.cursor_xy if cursor_xy is None else cursor_xy,
                resolved_seq=seq if previous.resolved_seq is not None else None,
            )
            self._last_motor_completion = time.monotonic()
            self._resume_after_decision()
            with self._stats_lock:
                self._stats["actions_completed"] += 1
                if pending is not None:
                    self._completion_samples_ms.append((self._last_motor_completion - pending[1]) * 1000)
                    del self._completion_samples_ms[:-512]
            return self._last_motor_completion

    def _capture_loop(self) -> None:
        interval = 1.0 / self.capture_fps
        while not self._stop.is_set():
            with self._latest_lock:
                self._capture_now.clear()
                started = time.monotonic()
                context_at_capture = self._motor_context
            try:
                frame = np.asarray(self.frame_provider())
                if frame.ndim != 3 or frame.shape[2] not in (3, 4) or frame.size == 0:
                    raise ValueError(f"frame_provider returned invalid RGB frame shape {frame.shape}")
                if frame.shape[2] == 4:
                    frame = frame[:, :, :3]
                frame = np.ascontiguousarray(frame[:, :, :3], dtype=np.uint8)
                with self._latest_lock:
                    if context_at_capture is not self._motor_context or started <= self._last_motor_completion:
                        # The provider was already reading pixels during injection.
                        continue
                    self._sequence += 1
                    self._latest_capture = (self._sequence, frame, started, context_at_capture)
                with self._stats_lock:
                    self._stats["frames_captured"] += 1
                self._capture_wakeup.set()
            except Exception as exc:
                self._set_error(exc)
                return
            self._capture_now.wait(max(0.0, interval - (time.monotonic() - started)))

    def _sender_loop(self) -> None:
        interval = 1.0 / self.stream_fps
        while not self._stop.is_set():
            started = time.monotonic()
            with self._latest_lock:
                self._send_now.clear()
                captured = self._latest_capture
            if captured is None or captured[0] == self._last_sent_sequence:
                self._capture_wakeup.wait(interval)
                self._capture_wakeup.clear()
                continue

            if self._is_h264:
                with self._metadata_lock:
                    inflight_full = len(self._metadata) >= self._metadata_cap
                if inflight_full:
                    self._send_now.wait(interval)
                    continue

            seq, frame, captured_at, motor_context = captured
            try:
                height, width = frame.shape[:2]
                fields = {
                    "instruction": self.instruction,
                    "width": int(width),
                    "height": int(height),
                    "seq": int(seq),
                    "session_id": self.client.session_id,
                    "capture_monotonic": captured_at,
                }
                if motor_context is not None:
                    fields["motor_context"] = {
                        "seq": motor_context.seq, "action": motor_context.action, "cursor_xy": motor_context.cursor_xy,
                    }
                    if motor_context.resolved_seq is not None:
                        fields["motor_context"]["resolved_seq"] = motor_context.resolved_seq
                    with self._latest_lock:
                        if motor_context is not self._motor_context:
                            continue
                if self._is_h264:
                    if (
                        self._h264_encoder is None
                        or self._h264_encoder.orig_width != int(width)
                        or self._h264_encoder.orig_height != int(height)
                    ):
                        if self._h264_encoder is not None:
                            self._h264_encoder.close()
                        self._h264_encoder = self._h264_cls(
                            int(width),
                            int(height),
                            fps=max(1, int(round(self.stream_fps))),
                            codec=self._h264_codec_name,
                            crf=self._h264_crf,
                            gop_size=self._h264_gop_size,
                        )
                        self._force_idr.set()
                    want_idr = self._force_idr.is_set()
                    nal_bytes, is_key = self._h264_encoder.encode_frame(frame, force_idr=want_idr)
                    if not nal_bytes:
                        continue
                    if want_idr and is_key:
                        self._force_idr.clear()
                    self._h264_wire_seq += 1
                    fields.update({
                        "h264_seq": int(self._h264_wire_seq),
                        "orig_w": int(width),
                        "orig_h": int(height),
                        "is_keyframe": bool(is_key),
                        "codec": self._h264_codec_name,
                    })
                    packet = self._pack_h264(nal_bytes, fields)
                    stored_source: Any = frame
                else:
                    jpeg = encode_turbo_jpeg(frame, quality=self.client.jpeg_quality)
                    header = json.dumps(fields).encode("utf-8")
                    packet = len(header).to_bytes(4, byteorder="big") + header + jpeg
                    stored_source = jpeg
                with self._metadata_lock:
                    self._metadata[seq] = (stored_source, captured_at, int(width), int(height), motor_context)
                    if not self._is_h264:
                        while len(self._metadata) > self._metadata_cap:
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
            self._send_now.wait(max(0.0, interval - (time.monotonic() - started)))

    def _receiver_loop(self) -> None:
        last_matched_at = time.monotonic()
        while not self._stop.is_set():
            if time.monotonic() - last_matched_at > self.client.timeout_s:
                self._set_error(TimeoutError("No sequence-matched VLA response before the stream timeout"))
                return
            try:
                if self._ws is None:
                    return
                raw_message = self._ws.recv()
                if not raw_message:
                    raise ConnectionError("VLA stream closed by the server")
                response = json.loads(raw_message)
                if not isinstance(response, dict):
                    continue
                if response.get("type") == "pli":
                    self._force_idr.set()
                    with self._stats_lock:
                        self._stats["pli_requests_received"] += 1
                    continue
                if response.get("type") == "cancelled":
                    continue
                seq = response.get("seq")
                if type(seq) is not int or seq < 1:
                    with self._stats_lock:
                        self._stats["responses_unmatched"] += 1
                    continue
                with self._latest_lock:
                    cancelled_cutoff = self._cancelled_through_seq
                if seq <= cancelled_cutoff or response.get("cancelled") is True:
                    with self._metadata_lock:
                        self._metadata.pop(seq, None)
                    with self._stats_lock:
                        self._stats["responses_cancelled"] += 1
                    continue
                with self._metadata_lock:
                    metadata = self._metadata.pop(seq, None)
                    if metadata is not None:
                        # The single inference worker coalesces older frames; clear superseded entries.
                        for old_seq in [k for k in self._metadata if k < seq]:
                            self._metadata.pop(old_seq, None)
                if metadata is None:
                    # The source frame was evicted or the response is malformed;
                    # never let an unpaired action reach the capability gate.
                    with self._stats_lock:
                        self._stats["responses_unmatched"] += 1
                    if response.get("resolve_before_next"):
                        raise RuntimeError("Cannot resolve an unmatched stream action")
                    continue
                with self._stats_lock:
                    self._stats["responses_matched"] += 1
                last_matched_at = time.monotonic()
                jpeg, captured_at, width, height, context = metadata
                if context is not None and not response.get("error"):
                    echoed = response.get("motor_context_seq")
                    if type(echoed) is not int or echoed != context.seq:
                        raise RuntimeError("VLA server did not acknowledge the source frame's motor context")
                    if context.resolved_seq is not None:
                        resolved = response.get("resolved_seq")
                        if type(resolved) is not int or resolved != context.resolved_seq:
                            raise RuntimeError("VLA server did not acknowledge the source frame's resolved decision")
                        if response.get("action") != "wait" and response.get("resolve_before_next") is not True:
                            raise RuntimeError("Missing VLA action synchronization")
                        with self._stats_lock:
                            self._stats["server_skipped_during_action"] += response.get("stream_skipped_during_action", 0)
                age_ms = max(0.0, (time.monotonic() - captured_at) * 1000.0)
                response["client_frame_seq"] = seq
                response["client_frame_age_ms"] = age_ms
                response["client_max_action_age_ms"] = self.max_action_age_ms
                response["client_frame_width"] = width
                response["client_frame_height"] = height
                item = {
                    "response": response,
                    "_source_jpeg": jpeg,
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

    def is_sequence_current(self, seq: int) -> bool:
        """Recheck cancellation for a proposal already delivered to a consumer."""
        with self._latest_lock:
            return (
                type(seq) is int and self._cancelled_through_seq < seq <= self._sequence
                and not self._stop.is_set()
            )

    def cancel_pending(self, through_seq: Optional[int] = None) -> int:
        """Full-duplex barge-in: abort queued/in-flight proposals up to ``through_seq``."""
        with self._latest_lock:
            if through_seq is not None and (type(through_seq) is not int or through_seq < 0):
                raise ValueError("through_seq must be a non-negative integer")
            target = self._sequence if through_seq is None else through_seq
            self._cancelled_through_seq = max(self._cancelled_through_seq, target)
            cutoff = self._cancelled_through_seq
            if self._pending_decision is not None and self._pending_decision[0] <= cutoff:
                self._pending_decision = None
            if self._latest_capture is not None and self._latest_capture[0] <= cutoff:
                self._latest_capture = None
            self._capture_now.set()
            self._send_now.set()

        # Drain any stale queued responses already delivered locally.
        kept: List[Dict[str, Any]] = []
        while True:
            try:
                item = self._result_queue.get_nowait()
            except queue.Empty:
                break
            if int(item.get("seq", 0)) > cutoff:
                kept.append(item)
        for item in kept[-1:]:
            try:
                self._result_queue.put_nowait(item)
            except queue.Full:
                pass

        with self._metadata_lock:
            for old_seq in [k for k in self._metadata if k <= cutoff]:
                self._metadata.pop(old_seq, None)
        with self._stats_lock:
            self._stats["barge_in_cancels"] += 1

        if self._is_h264:
            payload = json.dumps({"type": "cancel", "through_seq": cutoff}).encode("utf-8").decode("utf-8")
            with self._send_lock:
                if self._ws is not None:
                    self._ws.send(payload)
        return cutoff

    def next_result(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """One consumer. Requesting another decision skips any unexecuted proposal."""
        with self._latest_lock:
            if self._pending_decision is not None:
                self._motor_context = replace(self._motor_context, resolved_seq=self._pending_decision[0])
                self._resume_after_decision()
                with self._stats_lock:
                    self._stats["proposals_skipped"] += 1
        deadline = time.monotonic() + timeout if timeout is not None else None
        while True:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                # Even an unbounded caller needs to wake if a worker exits
                # without a final prediction (disconnect or capture error).
                result = self._result_queue.get(timeout=min(remaining, 0.1) if remaining is not None else 0.1)
            except queue.Empty as exc:
                error = self.error
                if error is not None:
                    raise RuntimeError(f"Continuous VLA frame stream failed: {error}") from error
                if self._stop.is_set():
                    raise RuntimeError("Continuous VLA frame stream stopped") from exc
                if deadline is None or time.monotonic() < deadline:
                    continue
                raise TimeoutError("Timed out waiting for a continuous VLA frame result") from exc
            error = self.error
            if error is not None:
                raise RuntimeError(f"Continuous VLA frame stream failed: {error}") from error
            if self._stop.is_set():
                raise RuntimeError("Continuous VLA frame stream stopped")
            with self._latest_lock:
                if result["seq"] <= self._cancelled_through_seq:
                    with self._stats_lock:
                        self._stats["responses_cancelled"] += 1
                    continue
                if result["capture_monotonic"] > self._last_motor_completion or result["response"].get("error"):
                    if result["response"].get("resolve_before_next") is True:
                        self._pending_decision = (result["seq"], result["capture_monotonic"])
                    break
            with self._stats_lock:
                self._stats["responses_before_motor_completion"] += 1
        jpeg = result.pop("_source_jpeg")
        age_ms = max(0.0, (time.monotonic() - result["capture_monotonic"]) * 1000.0)
        result["frame_age_ms"] = age_ms
        result["response"]["client_frame_age_ms"] = age_ms
        result["frame"] = None
        if age_ms <= self.max_action_age_ms and not result["response"].get("error"):
            result["frame"] = jpeg if isinstance(jpeg, np.ndarray) else decode_turbo_jpeg_to_numpy(jpeg)
        return result

    def stop(self) -> None:
        self._stop.set()
        self._capture_wakeup.set()
        self._capture_now.set()
        self._send_now.set()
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
        if self._h264_encoder is not None:
            self._h264_encoder.close()
            self._h264_encoder = None

    def __enter__(self) -> "ContinuousVLAFrameStream":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
