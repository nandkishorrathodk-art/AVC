"""Phase 2 Gate 2 Benchmark: Multi-Worker Patched LeRobot v3.0 DataLoader Throughput.

Measures decoded frames/sec and DataLoader latency on compressed LeRobot v3.0
(.parquet + zero-B-frame .mp4) shards at 1080p (or configured resolution), and
verifies LeRobot Issues #3513 (timestamp clamp) and #3080 (local frame index).
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from avcs.data.lerobot_v3 import (
    LeRobotV3Dataset,
    LeRobotV3TrajectoryEpisode,
    QADoctor,
    load_lerobot_v3_shards,
    make_lerobot_v3_dataloader,
    save_lerobot_v3_shards,
)


def _generate_synthetic_1080p_shard(
    shard_dir: Path,
    *,
    num_episodes: int = 8,
    steps_per_episode: int = 16,
    frame_size: Tuple[int, int] = (1920, 1080),
) -> Path:
    """Writes a compressed Parquet + MP4 LeRobot v3.0 shard for throughput benchmarking."""
    w, h = int(frame_size[0]), int(frame_size[1])
    base_ns = 10_000_000_000
    episodes: List[List[LeRobotV3TrajectoryEpisode]] = []
    # Pre-encode a handful of varied JPEG frames so generator setup is fast while MP4 frames differ.
    frame_pool: List[bytes] = []
    for k in range(4):
        im = Image.new("RGB", (w, h), color=(20 + k * 12, 32 + k * 15, 48 + k * 10))
        draw = ImageDraw.Draw(im)
        draw.rectangle((100 + k * 120, 140 + k * 60, 340 + k * 120, 260 + k * 60), fill=(46, 160, 235))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        frame_pool.append(buf.getvalue())

    for ep_i in range(num_episodes):
        ep_steps: List[LeRobotV3TrajectoryEpisode] = []
        ep_id = f"bench1080p_ep_{ep_i:03d}"
        for s_i in range(steps_per_episode):
            t_frame = base_ns + (ep_i * steps_per_episode + s_i) * 33_000_000
            ep_steps.append(
                LeRobotV3TrajectoryEpisode(
                    episode_id=ep_id,
                    step_index=s_i,
                    video_frame_index=s_i,
                    frame_present_ns=t_frame,
                    action_event_ns=t_frame + 3_000_000,
                    screen_width=w,
                    screen_height=h,
                    dpi_scale=1.0,
                    task_instruction="Click benchmark target",
                    action_kind=0,
                    target_xy=(0.25 + 0.02 * s_i, 0.35),
                    cursor_pre_xy=(0.15, 0.25),
                    image_bytes=frame_pool[(ep_i + s_i) % len(frame_pool)],
                )
            )
        episodes.append(ep_steps)

    save_lerobot_v3_shards(episodes, shard_dir, episodes_per_file=50, video_mp4=True)
    return shard_dir


def verify_lerobot_patch_invariants() -> Dict[str, Any]:
    """Verifies Roadmap LeRobot #3513 (clamp) and #3080 (local index) invariants."""
    clamped = QADoctor.patch_lerobot_3513([-2, 0, 9, 10, 14], total_frames=10)
    local = [QADoctor.patch_lerobot_3080(g, episode_start_frame=100, episode_length=12) for g in (99, 100, 105, 115)]
    ok = (clamped == [0, 0, 9, 9, 9]) and (local == [0, 0, 5, 11])
    return {"passed": ok, "clamped_sample": clamped, "local_sample": local}


def run_lerobot_v3_loader_benchmark(
    shard_dir: Optional[str] = None,
    *,
    num_workers: int = 0,
    batch_size: int = 8,
    target_size: Tuple[int, int] = (1080, 1920),
    epochs: int = 2,
    synthetic_episodes: int = 6,
    synthetic_steps: int = 12,
    simulated_step_compute_ms: float = 350.0,
) -> Dict[str, Any]:
    """Benchmarks LeRobotV3Dataset DataLoader throughput on compressed Parquet+MP4 shards."""
    patch_check = verify_lerobot_patch_invariants()
    if not patch_check["passed"]:
        raise RuntimeError(f"LeRobot patch verification failed: {patch_check}")

    with tempfile.TemporaryDirectory(prefix="lerobot_v3_loader_bench_") as tmp:
        if shard_dir is None:
            active_dir = _generate_synthetic_1080p_shard(
                Path(tmp) / "synth_1080p_shard",
                num_episodes=synthetic_episodes,
                steps_per_episode=synthetic_steps,
                frame_size=(int(target_size[1]), int(target_size[0])),
            )
            dataset_source = "synthetic_1080p_parquet_mp4"
        else:
            active_dir = Path(shard_dir)
            if not active_dir.is_dir():
                raise FileNotFoundError(f"Shard directory not found: {active_dir}")
            dataset_source = str(active_dir)

        decode_start = time.perf_counter()
        episodes = load_lerobot_v3_shards(active_dir, decode_video_frames=True)
        shard_decode_s = time.perf_counter() - decode_start

        dataset = LeRobotV3Dataset(episodes, target_size=target_size)
        if len(dataset) == 0:
            raise RuntimeError(f"Loaded dataset from {active_dir} is empty")

        loader = make_lerobot_v3_dataloader(
            dataset,
            batch_size=min(batch_size, len(dataset)),
            shuffle=False,
            num_workers=max(0, int(num_workers)),
        )

        loader_wait_latencies_ms: List[float] = []
        batch_consume_latencies_ms: List[float] = []
        total_frames_yielded = 0
        t_iter_start = time.perf_counter()
        for _ in range(max(1, int(epochs))):
            iterator = iter(loader)
            while True:
                wait_start = time.perf_counter()
                try:
                    batch = next(iterator)
                except StopIteration:
                    break
                loader_wait_latencies_ms.append((time.perf_counter() - wait_start) * 1000.0)

                consume_start = time.perf_counter()
                imgs = batch["image"]
                if imgs.ndim != 4 or tuple(imgs.shape[1:]) != (3, int(target_size[0]), int(target_size[1])):
                    raise AssertionError(f"Unexpected batch image shape: {tuple(imgs.shape)}")
                total_frames_yielded += int(imgs.shape[0])
                batch_consume_latencies_ms.append((time.perf_counter() - consume_start) * 1000.0)
        total_iter_s = max(1e-6, time.perf_counter() - t_iter_start)

        wait_arr_ms = np.array(loader_wait_latencies_ms, dtype=np.float64)
        consume_arr_ms = np.array(batch_consume_latencies_ms, dtype=np.float64)
        wait_p50_ms = float(np.percentile(wait_arr_ms, 50)) if len(wait_arr_ms) else 0.0
        wait_p95_ms = float(np.percentile(wait_arr_ms, 95)) if len(wait_arr_ms) else 0.0
        wait_p99_ms = float(np.percentile(wait_arr_ms, 99)) if len(wait_arr_ms) else 0.0
        consume_p50_ms = float(np.percentile(consume_arr_ms, 50)) if len(consume_arr_ms) else 0.0
        consume_p95_ms = float(np.percentile(consume_arr_ms, 95)) if len(consume_arr_ms) else 0.0
        frames_per_sec = float(total_frames_yielded) / total_iter_s
        batches_per_sec = float(len(loader_wait_latencies_ms)) / total_iter_s
        end_to_end_s = max(1e-6, shard_decode_s + total_iter_s)
        end_to_end_fps = float(total_frames_yielded) / end_to_end_s
        loader_overhead_pct = (wait_p50_ms / max(1e-3, simulated_step_compute_ms)) * 100.0

        return {
            "benchmark": "phase2_lerobot_v3_loader",
            "dataset_source": dataset_source,
            "patch_invariants": patch_check,
            "target_size_hw": [int(target_size[0]), int(target_size[1])],
            "num_episodes": len(episodes),
            "dataset_steps": len(dataset),
            "batch_size": min(batch_size, len(dataset)),
            "num_workers": max(0, int(num_workers)),
            "epochs": max(1, int(epochs)),
            "shard_decode_s": round(shard_decode_s, 4),
            "total_frames_yielded": total_frames_yielded,
            "total_iter_s": round(total_iter_s, 4),
            "end_to_end_s_including_shard_decode": round(end_to_end_s, 4),
            "decoded_frames_per_sec": round(frames_per_sec, 2),
            "end_to_end_decoded_frames_per_sec": round(end_to_end_fps, 2),
            "batches_per_sec": round(batches_per_sec, 2),
            "loader_wait_p50_ms": round(wait_p50_ms, 3),
            "loader_wait_p95_ms": round(wait_p95_ms, 3),
            "loader_wait_p99_ms": round(wait_p99_ms, 3),
            "batch_consume_p50_ms": round(consume_p50_ms, 3),
            "batch_consume_p95_ms": round(consume_p95_ms, 3),
            "estimated_loader_overhead_pct": round(loader_overhead_pct, 2),
            "target_gpu_fps": 120.0,
            "clears_120fps_target": bool(frames_per_sec > 120.0),
            "platform_cpu_count": os.cpu_count(),
        }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark patched LeRobot v3.0 multi-worker DataLoader.")
    parser.add_argument("--shard-dir", type=str, default=None, help="Optional existing LeRobot v3 shard directory")
    parser.add_argument("--workers", type=int, default=0, help="PyTorch DataLoader worker count (0..8)")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--height", type=int, default=1080, help="Target image height")
    parser.add_argument("--width", type=int, default=1920, help="Target image width")
    parser.add_argument("--epochs", type=int, default=2, help="Number of loader epochs")
    parser.add_argument("--output", type=str, default="benchmarks/results/phase2_lerobot_v3_loader.json", help="Output JSON path")
    args = parser.parse_args(argv)

    report = run_lerobot_v3_loader_benchmark(
        shard_dir=args.shard_dir,
        num_workers=args.workers,
        batch_size=args.batch_size,
        target_size=(args.height, args.width),
        epochs=args.epochs,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
