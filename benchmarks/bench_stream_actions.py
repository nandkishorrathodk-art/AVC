"""Measure continuous action scheduling on localhost with a virtual RGB task.

Run as a standalone process. No OS capture, OS input or model weights.
Both arms use the same client wakeups, virtual motor and simulated policy cost.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import secrets
import socket
import threading
import time

import numpy as np
import uvicorn

from avcs.runtime import vla_server
from avcs.runtime.vla_client import VLAClient


class ProbePolicy:
    """Read the position of one bright tile from the decoded image."""

    device = "cpu"

    def __init__(self, delay_ms):
        self.delay_s = delay_ms / 1000
        self.calls = 0

    def act(self, image, instruction, w, h, *, session_id, motor_context):
        self.calls += 1
        tiles = np.asarray(image)[100::200, 80::160, 1]
        time.sleep(self.delay_s)
        if tiles.max() < 160:
            return {"action": "stop", "authorized": True}
        y, x = np.unravel_index(tiles.argmax(), tiles.shape)
        return {"action": "left_click", "coordinate": [int(x * 160 + 80), int(y * 200 + 100)],
                "authorized": True, "peak_probability": 1.0}


def run_arm(client, sync, steps, motor_ms, policy):
    # The independent consumer accepts a virtual click only on the current
    # target. Every accepted click changes the next observation.
    targets = [(80 + (i * 3 % 8) * 160, 100 + (i % 4) * 200) for i in range(steps)]
    stage = 0

    def capture():
        i = stage
        rgb = np.full((800, 1280, 3), 32, dtype=np.uint8)
        if i < steps:
            x, y = targets[i]
            rgb[y-40:y+40, x-64:x+64] = (48, 220, 110)
        return rgb

    durations = []
    started = time.monotonic()
    start_calls = policy.calls
    with client.start_video_stream(
        capture, "Select each bright tile", capture_fps=30, stream_fps=8,
        track_motor_context=True, sync_actions=sync,
    ) as stream:
        for _ in range(steps + 1):
            result = stream.next_result(timeout=5)
            response = result["response"]
            if response.get("error") or result["frame"] is None:
                raise RuntimeError(f"Missing fresh frame or server failure at step {stage}")
            if stage == steps:
                if response.get("action") != "stop":
                    raise RuntimeError("Missing terminal stop")
                break
            x, y = targets[stage]
            if (response.get("action") != "left_click" or response.get("coordinate") != [x, y]
                    or response.get("authorized") is not True or not 0.75 <= response["peak_probability"] <= 1):
                raise RuntimeError(f"Invalid virtual action at step {stage}")
            time.sleep(motor_ms / 1000)
            stage += 1
            completed = stream.record_motor_completion(result["seq"], "left_click", (x / 1280, y / 800))
            durations.append((completed - result["capture_monotonic"]) * 1000)
        elapsed_ms = (time.monotonic() - started) * 1000
        stats = stream.stats
    return {
        "sync_actions": sync, "clicks": stage, "stop_received": True,
        "task_ms": round(elapsed_ms, 2), "policy_calls_started": policy.calls - start_calls,
        "capture_to_virtual_click_ms": {
            f"p{q}": round(sorted(durations)[math.ceil(q * len(durations) / 100) - 1], 2)
            for q in (50, 95)
        },
        "stats": stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--inference-ms", type=float, default=150)
    parser.add_argument("--motor-ms", type=float, default=40)
    parser.add_argument("--output", type=Path, default=Path("runs/stream_actions.json"))
    args = parser.parse_args()
    if min(args.steps, args.rounds) < 1 or not all(
        math.isfinite(x) and x >= 0 for x in (args.inference_ms, args.motor_ms)
    ):
        parser.error("Choose positive step/round counts and finite nonnegative delays")
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    key = secrets.token_urlsafe(24)
    vla_server.set_api_key(key)
    report = {
        "scope": "Authenticated localhost WebSocket, synthetic RGB, simulated policy and motor, no GPU or WAN",
        "resolution": [1280, 800], "capture_fps_requested": 30, "send_fps_requested": 8,
        "policy_sleep_ms": args.inference_ms, "motor_sleep_ms": args.motor_ms, "runs": [],
    }
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(vla_server.app, log_level="error", lifespan="off"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Local benchmark server failed to start")
                time.sleep(0.01)
            for i in range(args.rounds):
                for sync in (bool(i % 2), not bool(i % 2)):
                    policy = ProbePolicy(args.inference_ms)
                    vla_server.set_fast_engine(policy)
                    client = VLAClient(server_url=url, api_key=key)
                    run = run_arm(client, sync, args.steps, args.motor_ms, policy)
                    report["runs"].append(run)
                    print(f"sync={sync} task_ms={run['task_ms']} calls={run['policy_calls_started']}", flush=True)
        finally:
            server.should_exit = True
            thread.join(5)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
