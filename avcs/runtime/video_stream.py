"""Real-time H.264 Annex-B continuous video streaming codec & framing (PyAV).

Provides a zero-external-infra continuous desktop video transport for ``/ws/stream``:
- ``H264StreamEncoder``: zero-latency H.264 Annex-B encoder (``libx264`` yuv420p or
  ``libx264rgb`` rgb24 for crisp UI text) with ``bf=0``, ``repeat-headers=1``, and
  on-demand IDR keyframe insertion (``force_idr=True``).
- ``H264StreamDecoder``: low-delay H.264 Annex-B decoder with fail-closed sequence
  continuity and keyframe-sync checks (returns ``needs_keyframe=True`` on loss/gap/sync
  failure so the server emits a ``pli`` recovery request immediately).
- Binary packet framing: ``[4-byte uint32 BE header_len][UTF-8 JSON][Annex-B bytes]``.

Notes:
- This is a reliable WebSocket/TCP H.264 transport; WebRTC/UDP (``aiortc``) and live
  Opus audio are separate future layers.
- Never silently degrades odd dimensions or drops frames behind the decoder's back:
  callers decode every P-frame in arrival order and coalesce *decoded* RGB frames
  for GPU inference.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np

try:
    import av
except ImportError:  # pragma: no cover - optional runtime dependency
    av = None


def _require_av() -> Any:
    if av is None:
        raise ImportError(
            "PyAV ('av') is required for H.264 continuous live video streaming: pip install av"
        )
    return av


def contains_h264_idr(annex_b: Union[bytes, bytearray, memoryview]) -> bool:
    """Return True if an Annex-B H.264 access unit contains an IDR slice (NAL type 5)."""
    data = bytes(annex_b) if isinstance(annex_b, memoryview) else annex_b
    n = len(data)
    i = 0
    while i < n - 3:
        if data[i] == 0 and data[i + 1] == 0:
            if data[i + 2] == 1:
                nal_start = i + 3
            elif i + 3 < n and data[i + 2] == 0 and data[i + 3] == 1:
                nal_start = i + 4
            else:
                i += 1
                continue
            if nal_start < n and (data[nal_start] & 0x1F) == 5:
                return True
            i = nal_start + 1
        else:
            i += 1
    return False


def pack_h264_packet(nal_bytes: bytes, header: Dict[str, Any]) -> bytes:
    """Frame one Annex-B access unit with a 4-byte length-prefixed JSON header."""
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return len(header_bytes).to_bytes(4, byteorder="big") + header_bytes + nal_bytes


def unpack_h264_packet(raw: Union[bytes, bytearray, memoryview]) -> Tuple[Dict[str, Any], bytes]:
    """Parse a binary ``/ws/stream`` packet into ``(header_dict, annex_b_bytes)``."""
    mv = memoryview(raw) if not isinstance(raw, memoryview) else raw
    if len(mv) < 5:
        raise ValueError("H.264 stream packet too short")
    header_len = int.from_bytes(mv[:4].tobytes(), byteorder="big")
    if header_len <= 0 or 4 + header_len > len(mv):
        raise ValueError(f"Invalid H.264 packet header length: {header_len}")
    header = json.loads(mv[4 : 4 + header_len].tobytes().decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("H.264 packet header JSON must be an object")
    nal_bytes = mv[4 + header_len :].tobytes()
    return header, nal_bytes


def _ensure_rgb_uint8(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"Expected HxWx3 or HxWx4 image array, got shape {arr.shape}")
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


class H264StreamEncoder:
    """Zero-latency PyAV H.264 Annex-B encoder for continuous desktop RGB frames."""

    def __init__(
        self,
        width: int,
        height: int,
        *,
        fps: int = 30,
        codec: str = "libx264",
        crf: Optional[int] = None,
        gop_size: int = 60,
        preset: str = "ultrafast",
        threads: int = 2,
    ) -> None:
        _require_av()
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        if fps <= 0:
            raise ValueError("fps must be positive")
        if gop_size <= 0:
            raise ValueError("gop_size must be positive")

        self.orig_width = int(width)
        self.orig_height = int(height)
        # yuv420p requires even dimensions; pad transparently and transmit orig_w/orig_h.
        self.codec_name = str(codec)
        self.is_rgb_codec = self.codec_name == "libx264rgb"
        self.pix_fmt = "rgb24" if self.is_rgb_codec else "yuv420p"
        self.enc_width = self.orig_width + (self.orig_width % 2)
        self.enc_height = self.orig_height + (self.orig_height % 2)
        self.fps = int(fps)
        self.gop_size = int(gop_size)
        self.crf = int(18 if self.is_rgb_codec else 22) if crf is None else int(crf)
        self.preset = str(preset)
        self.threads = max(1, int(threads))

        ctx = av.CodecContext.create(self.codec_name, "w")
        ctx.width = self.enc_width
        ctx.height = self.enc_height
        ctx.pix_fmt = self.pix_fmt
        from fractions import Fraction

        ctx.time_base = Fraction(1, self.fps)
        ctx.framerate = Fraction(self.fps, 1)
        ctx.gop_size = self.gop_size
        ctx.max_b_frames = 0
        ctx.thread_count = self.threads
        opts = {
            "preset": self.preset,
            "tune": "zerolatency",
            "crf": str(self.crf),
            "bf": "0",
            "repeat-headers": "1",
        }
        if self.is_rgb_codec:
            opts["rgb"] = "1"
        ctx.options = opts
        ctx.open()
        self._ctx = ctx
        self._pts = 0

        self.frames_encoded = 0
        self.keyframes_encoded = 0
        self.bytes_encoded = 0

    def encode_frame(self, rgb: np.ndarray, *, force_idr: bool = False) -> Tuple[bytes, bool]:
        """Encode one RGB frame into an Annex-B H.264 access unit.

        Returns ``(annex_b_bytes, is_keyframe)``.
        """
        if self._ctx is None:
            raise RuntimeError("H264StreamEncoder is closed")
        arr = _ensure_rgb_uint8(rgb)
        h, w, _ = arr.shape
        if w != self.orig_width or h != self.orig_height:
            raise ValueError(
                f"Frame size {w}x{h} does not match encoder size {self.orig_width}x{self.orig_height}"
            )
        if self.enc_width != w or self.enc_height != h:
            pad_h = self.enc_height - h
            pad_w = self.enc_width - w
            arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")

        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
        if self.pix_fmt != "rgb24":
            frame = frame.reformat(format=self.pix_fmt)
        frame.pts = self._pts
        self._pts += 1
        if force_idr or self.frames_encoded == 0:
            frame.pict_type = av.video.frame.PictureType.I

        packets = self._ctx.encode(frame)
        chunks = [bytes(pkt) for pkt in packets]
        is_key = any(bool(pkt.is_keyframe) for pkt in packets)
        annex_b = b"".join(chunks)
        if not is_key and annex_b:
            is_key = contains_h264_idr(annex_b)

        self.frames_encoded += 1
        if is_key:
            self.keyframes_encoded += 1
        self.bytes_encoded += len(annex_b)
        return annex_b, is_key

    def close(self) -> None:
        if self._ctx is not None:
            try:
                self._ctx.close()
            except Exception:
                pass
            self._ctx = None

    def __enter__(self) -> "H264StreamEncoder":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class H264StreamDecoder:
    """Low-delay PyAV H.264 Annex-B decoder with fail-closed IDR/sequence sync."""

    def __init__(self, codec: str = "h264") -> None:
        _require_av()
        self.codec_name = str(codec)
        self._ctx: Optional[Any] = None
        self._reset_context()
        self.synced_idr = False
        self.last_seq: Optional[int] = None
        self.frames_decoded = 0
        self.pli_requests = 0

    def _reset_context(self) -> None:
        if self._ctx is not None:
            try:
                self._ctx.close()
            except Exception:
                pass
        ctx = av.CodecContext.create(self.codec_name, "r")
        ctx.thread_count = 1  # Zero frame-threading lag for real-time decoding.
        ctx.open()
        self._ctx = ctx

    def _latch_recovery(self) -> None:
        self._reset_context()
        self.synced_idr = False

    def reset(self) -> None:
        self._reset_context()
        self.synced_idr = False
        self.last_seq = None

    def decode_access_unit(
        self,
        annex_b: bytes,
        *,
        seq: Optional[int] = None,
        orig_wh: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Optional[np.ndarray], bool]:
        """Decode one Annex-B access unit in arrival order.

        Returns ``(rgb_ndarray_or_none, needs_keyframe)``. When ``needs_keyframe`` is
        True, callers must emit a ``pli`` recovery message and skip inference until
        the next IDR keyframe arrives.
        """
        if self._ctx is None:
            raise RuntimeError("H264StreamDecoder is closed")
        if not annex_b:
            self._latch_recovery()
            self.pli_requests += 1
            return None, True

        is_idr = contains_h264_idr(annex_b)
        if seq is not None:
            if isinstance(seq, bool):
                self._latch_recovery()
                self.pli_requests += 1
                return None, True
            try:
                seq_int = int(seq)
                if str(seq).strip() != str(seq_int) and not isinstance(seq, int):
                    raise ValueError("non-integer seq")
            except (TypeError, ValueError):
                self._latch_recovery()
                self.pli_requests += 1
                return None, True
        else:
            seq_int = None

        # Never let a reordered/duplicate older packet rewind last_seq or decode stale refs.
        if self.last_seq is not None and seq_int is not None and seq_int <= self.last_seq:
            self._latch_recovery()
            self.pli_requests += 1
            return None, True

        # Detect sequence gap -> reference buffer may be stale until a new IDR.
        if self.last_seq is not None and seq_int is not None and seq_int != self.last_seq + 1:
            if not is_idr:
                self._latch_recovery()
                self.last_seq = seq_int
                self.pli_requests += 1
                return None, True
            self._reset_context()
            self.synced_idr = False

        if not self.synced_idr:
            if not is_idr:
                self.pli_requests += 1
                return None, True
            self.synced_idr = True

        try:
            pkt = av.Packet(annex_b)
            frames = self._ctx.decode(pkt)
        except Exception:
            self.reset()
            self.pli_requests += 1
            return None, True

        if not frames:
            self._latch_recovery()
            self.pli_requests += 1
            return None, True

        rgb = frames[-1].to_ndarray(format="rgb24")
        if orig_wh is not None and orig_wh[0] > 0 and orig_wh[1] > 0:
            ow, oh = int(orig_wh[0]), int(orig_wh[1])
            if rgb.shape[1] >= ow and rgb.shape[0] >= oh:
                rgb = np.ascontiguousarray(rgb[:oh, :ow, :3])
        if seq_int is not None:
            self.last_seq = seq_int
        self.frames_decoded += 1
        return rgb, False

    def close(self) -> None:
        if self._ctx is not None:
            try:
                self._ctx.close()
            except Exception:
                pass
            self._ctx = None

    def __enter__(self) -> "H264StreamDecoder":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class H264VideoStreamClient:
    """Continuous H.264 WebSocket client streaming live desktop frames to ``/ws/stream``."""

    def __init__(
        self,
        server_url: str,
        frame_provider: Callable[[], np.ndarray],
        instruction: str,
        *,
        api_key: Optional[str] = None,
        session_id: Optional[str] = None,
        stream_fps: float = 30.0,
        codec: str = "libx264",
        crf: Optional[int] = None,
        gop_size: int = 60,
        timeout_s: float = 15.0,
        on_response: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        import websocket as ws_mod

        if stream_fps <= 0:
            raise ValueError("stream_fps must be positive")
        self._ws_mod = ws_mod
        self.server_url = server_url.rstrip("/")
        self.frame_provider = frame_provider
        self.instruction = str(instruction)
        self.api_key = api_key
        self.session_id = session_id
        self.stream_fps = float(stream_fps)
        self.codec = str(codec)
        self.crf = crf
        self.gop_size = int(gop_size)
        self.timeout_s = float(timeout_s)
        self.on_response = on_response

        self._ws: Optional[Any] = None
        self._encoder: Optional[H264StreamEncoder] = None
        self._stop_event = threading.Event()
        self._force_idr = threading.Event()
        self._force_idr.set()  # Always start with an IDR keyframe.
        self._send_thread: Optional[threading.Thread] = None
        self._recv_thread: Optional[threading.Thread] = None
        self._seq = 0
        self.error: Optional[Exception] = None
        self.pli_received = 0
        self.responses_received = 0

    def _ws_url(self) -> str:
        base = self.server_url
        for suffix in ("/ws/stream", "/ws/act", "/act", "/ws"):
            if base.endswith(suffix):
                base = base[: -len(suffix)].rstrip("/")
                break
        if base.startswith("http://"):
            base = "ws://" + base[7:]
        elif base.startswith("https://"):
            base = "wss://" + base[8:]
        elif not (base.startswith("ws://") or base.startswith("wss://")):
            base = "ws://" + base
        return f"{base}/ws/stream"

    def start(self) -> "H264VideoStreamClient":
        headers = []
        if self.api_key:
            headers = [f"X-API-Key: {self.api_key}", f"Authorization: Bearer {self.api_key}"]
        self._ws = self._ws_mod.create_connection(
            self._ws_url(),
            timeout=self.timeout_s,
            header=headers or None,
        )
        self._stop_event.clear()
        self._send_thread = threading.Thread(target=self._send_loop, daemon=True)
        self._recv_thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._send_thread.start()
        self._recv_thread.start()
        return self

    def _send_loop(self) -> None:
        period = 1.0 / self.stream_fps
        next_at = time.monotonic()
        try:
            while not self._stop_event.is_set():
                raw_frame = self.frame_provider()
                rgb = _ensure_rgb_uint8(raw_frame)
                h, w, _ = rgb.shape
                if (
                    self._encoder is None
                    or self._encoder.orig_width != w
                    or self._encoder.orig_height != h
                ):
                    if self._encoder is not None:
                        self._encoder.close()
                    self._encoder = H264StreamEncoder(
                        w,
                        h,
                        fps=max(1, int(round(self.stream_fps))),
                        codec=self.codec,
                        crf=self.crf,
                        gop_size=self.gop_size,
                    )
                    self._force_idr.set()

                want_idr = self._force_idr.is_set()
                nal_bytes, is_key = self._encoder.encode_frame(rgb, force_idr=want_idr)
                if not nal_bytes:
                    self._stop_event.wait(period)
                    next_at = time.monotonic() + period
                    continue
                if want_idr and is_key:
                    self._force_idr.clear()
                self._seq += 1
                header: Dict[str, Any] = {
                    "seq": self._seq,
                    "instruction": self.instruction,
                    "width": w,
                    "height": h,
                    "orig_w": w,
                    "orig_h": h,
                    "is_keyframe": bool(is_key),
                    "codec": self.codec,
                    "capture_monotonic": time.monotonic(),
                }
                if self.session_id:
                    header["session_id"] = self.session_id
                assert self._ws is not None
                self._ws.send_binary(pack_h264_packet(nal_bytes, header))

                next_at += period
                wait_s = next_at - time.monotonic()
                if wait_s > 0:
                    self._stop_event.wait(wait_s)
                else:
                    next_at = time.monotonic()
        except Exception as exc:
            if not self._stop_event.is_set():
                self.error = exc
                self._stop_event.set()

    def _recv_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                assert self._ws is not None
                msg = self._ws.recv()
                if not msg:
                    if not self._stop_event.is_set():
                        self.error = ConnectionError("H.264 stream closed by server")
                        self._stop_event.set()
                    break
                payload = json.loads(msg) if isinstance(msg, str) else json.loads(msg.decode("utf-8"))
                if payload.get("type") == "pli":
                    self.pli_received += 1
                    self._force_idr.set()
                    continue
                self.responses_received += 1
                if self.on_response is not None:
                    self.on_response(payload)
        except Exception as exc:
            if not self._stop_event.is_set():
                self.error = exc
                self._stop_event.set()

    def stop(self) -> None:
        self._stop_event.set()
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None
        if self._send_thread is not None:
            self._send_thread.join(timeout=2.0)
        if self._recv_thread is not None:
            self._recv_thread.join(timeout=2.0)
        if self._encoder is not None and (self._send_thread is None or not self._send_thread.is_alive()):
            self._encoder.close()
            self._encoder = None

    def __enter__(self) -> "H264VideoStreamClient":
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.stop()


__all__ = [
    "H264StreamDecoder",
    "H264StreamEncoder",
    "H264VideoStreamClient",
    "contains_h264_idr",
    "pack_h264_packet",
    "unpack_h264_packet",
]
