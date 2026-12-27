"""Real 1920x1200 desktop wire-codec benchmark: Turbo JPEG vs PyAV H.264.

Measures exact bytes/frame, implied Mbps at 8/30 FPS, encode/decode ms, PSNR (dB),
and high-contrast edge MAE (UI text fidelity proxy) on consecutive real frames from
``runs/golden_corpus_119/videos/chunk-000/*.mp4``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List

import av
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from avcs.runtime.turbo_jpeg import decode_turbo_jpeg_to_numpy, encode_turbo_jpeg
from avcs.runtime.video_stream import H264StreamDecoder, H264StreamEncoder


def load_real_frames(video_path: Path, max_frames: int = 45) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    with av.open(str(video_path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) >= max_frames:
                break
    if len(frames) < 5:
        raise RuntimeError(f"Video {video_path} had too few frames: {len(frames)}")
    return frames


def psnr_db(ref: np.ndarray, rec: np.ndarray) -> float:
    diff = ref.astype(np.float32) - rec.astype(np.float32)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def edge_mae(ref: np.ndarray, rec: np.ndarray) -> float:
    # Approximate sharp UI glyph/border pixels via horizontal+vertical gradient threshold.
    gray = ref.astype(np.float32).mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    mask = (gx + gy) > 25.0
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs(ref.astype(np.float32) - rec.astype(np.float32))[mask]))


def pct(values: List[float], q: float) -> float:
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((q / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def bench_jpeg(frames: List[np.ndarray], quality: int) -> Dict[str, Any]:
    sizes: List[int] = []
    enc_ms: List[float] = []
    dec_ms: List[float] = []
    psnrs: List[float] = []
    edges: List[float] = []
    for f in frames:
        t0 = time.perf_counter()
        blob = encode_turbo_jpeg(f, quality=quality)
        t1 = time.perf_counter()
        rec = decode_turbo_jpeg_to_numpy(blob)
        t2 = time.perf_counter()
        sizes.append(len(blob))
        enc_ms.append((t1 - t0) * 1000.0)
        dec_ms.append((t2 - t1) * 1000.0)
        psnrs.append(psnr_db(f, rec))
        edges.append(edge_mae(f, rec))
    mean_bytes = statistics.mean(sizes)
    return {
        "codec": f"jpeg_q{quality}_420",
        "frames": len(frames),
        "bytes_mean": round(mean_bytes, 1),
        "bytes_p50": round(statistics.median(sizes), 1),
        "bytes_p90": pct([float(x) for x in sizes], 90),
        "mbps_at_8fps": round(mean_bytes * 8 * 8 / 1e6, 2),
        "mbps_at_30fps": round(mean_bytes * 8 * 30 / 1e6, 2),
        "enc_p50_ms": round(statistics.median(enc_ms), 2),
        "enc_p95_ms": pct(enc_ms, 95),
        "dec_p50_ms": round(statistics.median(dec_ms), 2),
        "dec_p95_ms": pct(dec_ms, 95),
        "psnr_mean_db": round(statistics.mean(psnrs), 2),
        "edge_mae_mean": round(statistics.mean(edges), 2),
    }


def bench_h264(frames: List[np.ndarray], codec: str, crf: int, gop: int = 60) -> Dict[str, Any]:
    h, w, _ = frames[0].shape
    sizes: List[int] = []
    p_sizes: List[int] = []
    idr_sizes: List[int] = []
    enc_ms: List[float] = []
    dec_ms: List[float] = []
    psnrs: List[float] = []
    edges: List[float] = []
    with H264StreamEncoder(w, h, fps=30, codec=codec, crf=crf, gop_size=gop) as enc, H264StreamDecoder() as dec:
        for seq, f in enumerate(frames, start=1):
            t0 = time.perf_counter()
            nal, is_key = enc.encode_frame(f)
            t1 = time.perf_counter()
            rec, needs_key = dec.decode_access_unit(nal, seq=seq, orig_wh=(w, h))
            t2 = time.perf_counter()
            if needs_key or rec is None:
                raise RuntimeError(f"Unexpected decode sync failure on {codec} seq={seq}")
            sizes.append(len(nal))
            (idr_sizes if is_key else p_sizes).append(len(nal))
            enc_ms.append((t1 - t0) * 1000.0)
            dec_ms.append((t2 - t1) * 1000.0)
            psnrs.append(psnr_db(f, rec))
            edges.append(edge_mae(f, rec))
    mean_bytes = statistics.mean(sizes)
    return {
        "codec": f"{codec}_crf{crf}_gop{gop}",
        "frames": len(frames),
        "bytes_mean": round(mean_bytes, 1),
        "bytes_idr_mean": round(statistics.mean(idr_sizes), 1) if idr_sizes else 0.0,
        "bytes_pframe_mean": round(statistics.mean(p_sizes), 1) if p_sizes else 0.0,
        "bytes_p50": round(statistics.median(sizes), 1),
        "bytes_p90": pct([float(x) for x in sizes], 90),
        "mbps_at_8fps": round(mean_bytes * 8 * 8 / 1e6, 2),
        "mbps_at_30fps": round(mean_bytes * 8 * 30 / 1e6, 2),
        "enc_p50_ms": round(statistics.median(enc_ms), 2),
        "enc_p95_ms": pct(enc_ms, 95),
        "dec_p50_ms": round(statistics.median(dec_ms), 2),
        "dec_p95_ms": pct(dec_ms, 95),
        "psnr_mean_db": round(statistics.mean(psnrs), 2),
        "edge_mae_mean": round(statistics.mean(edges), 2),
    }


def main() -> None:
    videos = sorted((REPO_ROOT / "runs" / "golden_corpus_119" / "videos" / "chunk-000").glob("*.mp4"))
    if not videos:
        raise RuntimeError("No real Windows videos found in runs/golden_corpus_119/videos/chunk-000")
    sample_vid = videos[0]
    frames = load_real_frames(sample_vid, max_frames=45)
    h, w, _ = frames[0].shape
    print(f"Loaded {len(frames)} real frames ({w}x{h}) from {sample_vid.name}")
    results = [
        bench_jpeg(frames, 68),
        bench_jpeg(frames, 85),
        bench_h264(frames, "libx264", crf=22, gop=60),
        bench_h264(frames, "libx264rgb", crf=18, gop=60),
    ]
    out_path = REPO_ROOT / "benchmarks" / "results" / "wire_video_codec_bench.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"video": sample_vid.name, "resolution": [w, h], "results": results}
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for r in results:
        print(json.dumps(r))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
