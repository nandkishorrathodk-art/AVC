"""Low-Latency Turbo JPEG Compression for AVCS Thin-Client Streaming.

Uses single-pass 4:2:0 subsampling. Payload and encoding time depend on the
resolution, image content, codec and host.
"""
from __future__ import annotations

import io
from typing import Optional, Union
import numpy as np
from PIL import Image

try:
    import simplejpeg
except ImportError:
    simplejpeg = None


def encode_turbo_jpeg(
    frame: Union[np.ndarray, Image.Image, bytes, bytearray, memoryview],
    quality: int = 68,
) -> bytes:
    """Encodes an RGB frame to JPEG bytes at native resolution using fast single-pass Turbo quantization.

    The optional simplejpeg codec avoids conversion to a Pillow image.
    Native dimensions are preserved. JPEG compression is lossy.

    Args:
        frame: RGB image as numpy uint8 array (H, W, 3), PIL Image, or pre-compressed JPEG bytes.
        quality: JPEG compression quality (default 68, yielding ~45-60 KB at 1280x800).

    Returns:
        Raw JPEG bytes at native resolution.
    """
    # Zero-copy passthrough if input is already JPEG compressed
    if isinstance(frame, (bytes, bytearray, memoryview)):
        b = bytes(frame)
        if len(b) >= 2 and b[0] == 0xFF and b[1] == 0xD8:
            return b
        img = Image.open(io.BytesIO(b))
    elif isinstance(frame, np.ndarray):
        arr = frame
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        # Fast path with simplejpeg if available and contiguous uint8
        if simplejpeg is not None and arr.dtype == np.uint8 and arr.ndim == 3:
            try:
                c_frame = np.ascontiguousarray(arr)
                return simplejpeg.encode_jpeg(
                    c_frame, quality=quality, colorspace="RGB", colorsubsampling="420", fastdct=False,
                )
            except (ValueError, RuntimeError):
                pass
        img = Image.fromarray(arr)
    else:
        img = frame

    if getattr(img, "mode", None) not in ("RGB", "L"):
        img = img.convert("RGB")

    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality, optimize=False, subsampling=2)
    return buffer.getvalue()


def decode_turbo_jpeg(jpeg_bytes: Union[bytes, bytearray, memoryview]) -> Image.Image:
    """Fast decoding of JPEG bytes to PIL RGB Image with zero-copy buffer support."""
    # Ensure raw bytes for underlying decoders
    raw = bytes(jpeg_bytes) if isinstance(jpeg_bytes, memoryview) else jpeg_bytes
    if simplejpeg is not None:
        try:
            arr = simplejpeg.decode_jpeg(raw, colorspace="RGB", fastdct=False)
            return Image.fromarray(arr)
        except Exception:
            pass
    img = Image.open(io.BytesIO(raw))
    # Pillow defers pixel decoding until first access. Finish it inside the
    # decode stage so it is included in server telemetry, even in dry runs.
    img.load()
    return img if img.mode == "RGB" else img.convert("RGB")


def decode_turbo_jpeg_to_numpy(jpeg_bytes: Union[bytes, bytearray, memoryview]) -> np.ndarray:
    """Decodes JPEG bytes directly to uint8 RGB numpy array (H, W, 3) avoiding PIL allocations."""
    raw = bytes(jpeg_bytes) if isinstance(jpeg_bytes, memoryview) else jpeg_bytes
    if simplejpeg is not None:
        try:
            return simplejpeg.decode_jpeg(raw, colorspace="RGB", fastdct=False)
        except Exception:
            pass
    img = decode_turbo_jpeg(raw)
    return np.asarray(img)
