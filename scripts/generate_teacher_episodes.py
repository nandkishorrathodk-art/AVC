"""Generate Zero-Human-Video Pure-RGB LeRobot v3.0 Episodes via Automated Teacher Factory.

Usage:
    python -m scripts.generate_teacher_episodes --num-episodes 40 --output-dir data/teacher_sandbox_v1
    python -m scripts.generate_teacher_episodes --backend playwright --num-episodes 20
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from avcs.data.teacher_factory import generate_teacher_corpus


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-Human-Video Teacher Data Factory (Pure-RGB LeRobot v3.0 Generator)"
    )
    parser.add_argument("--output-dir", type=str, default="data/teacher_sandbox_v1")
    parser.add_argument("--num-episodes", type=int, default=24)
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "playwright", "desktop_sandbox"],
        help="Teacher renderer/runner backend (auto uses Playwright if Chromium is ready, else desktop_sandbox)",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--no-video-mp4", action="store_true", help="Store image_b64 in shards instead of MP4")
    args = parser.parse_args(argv)

    summary = generate_teacher_corpus(
        output_dir=args.output_dir,
        num_episodes=args.num_episodes,
        backend=args.backend,
        seed=args.seed,
        width=args.width,
        height=args.height,
        video_mp4=not args.no_video_mp4,
    )
    print(json.dumps(summary, indent=2))
    out_posix = Path(args.output_dir).as_posix()
    print(
        "\n[NEXT] Pointer-preserving training command (keeps GUI-Actor-3B 61-73% pointer locked):\n"
        f"python kaggle/train_vla_gui_actor.py --model-backend gui_actor_3b --freeze-pointer-head "
        f"--dataset-source lerobot_v3 --dataset-paths {out_posix} --enable-scroll"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
