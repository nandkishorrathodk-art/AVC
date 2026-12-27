"""AVCS Step 6.1: Live Windows 11 Closed-Loop Client (WebSocket + Turbo JPEG).

Captures active desktop via Win32FastCapture (10.8ms envelope), encodes with low-latency
Turbo JPEG (<15ms, <35KB), dispatches frame to the remote or local VLA server via
persistent WebSocket (/ws/act) with Assistant Prefill, parses the predicted physical
action coordinate, and executes actuation via WindowsComputer.
"""
__test__ = False  # Prevent pytest from treating this live CLI script as a test

import argparse
import base64
import io
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from forge.vision.capture import Win32FastCapture
from avcs.os_io.computer import WindowsComputer
from avcs.protocol.actions import Action, ActionKind
from avcs.runtime.turbo_jpeg import encode_turbo_jpeg
from avcs.runtime.vla_client import VLAClient
from avcs.runtime.deployment_spec import LocalPerceivedLatencyMeasurement, RealisticKaggleCloudflareProjection

SERVER_URL = "https://affairs-counting-massive-feeds.trycloudflare.com"


def test_live_step(
    instruction: str = "Perform a left click on the taskbar search bar at the bottom",
    actuate: bool = False,
    server_url: str = SERVER_URL,
    use_websocket: bool = True,
    client: Optional[VLAClient] = None,
    frame_provider: Optional[Callable[[], np.ndarray]] = None,
) -> Dict[str, Any]:
    protocol = "Persistent WebSocket (/ws/act)" if use_websocket else "HTTP POST (/act)"
    print("=" * 70)
    print("AVCS LIVE WINDOWS 11 CLOSED-LOOP TEST (STEP 6.1)")
    print(f"Target Server:       {server_url}")
    print(f"Transport Protocol:  {protocol}")
    print(f"Instruction:         '{instruction}'")
    print(f"Assistant Prefill:   " + '{"action": "left_click", "coordinate": [')
    print(f"Hardware Actuation:  {'ENABLED (Physical Mouse/Keyboard)' if actuate else 'DISABLED (Dry-Run)'}")
    print("=" * 70)

    # 1. Capture screen via Win32FastCapture (native Windows GDI)
    t_cap_start = time.perf_counter()
    capture_source = "win32"
    try:
        if frame_provider is not None:
            capture_source = "fixture"
            raw_frame = frame_provider()
        else:
            with Win32FastCapture(target_size=(1280, 800)) as capture:
                raw_frame = capture.grab()
    except Exception as cap_err:
        if frame_provider is not None or actuate:
            raise
        capture_source = "synthetic_fallback"
        print(f"[1/4] Desktop capture unavailable ({cap_err}). Using a synthetic frame.")
        raw_frame = np.full((800, 1280, 3), 240, dtype=np.uint8)
    t_cap_ms = (time.perf_counter() - t_cap_start) * 1000.0
    print(f"[1/4] Frame ready in {t_cap_ms:.2f} ms | Source: {capture_source} | Shape: {raw_frame.shape}")

    # 2 & 3. Turbo JPEG Encode and Dispatch via Client
    own_client = False
    if client is None:
        client = VLAClient(server_url=server_url, use_websocket=use_websocket, jpeg_quality=68)
        own_client = True

    try:
        result = client.act(raw_frame, instruction=instruction, width=1280, height=800)
    finally:
        if own_client:
            client.close()

    t_enc_ms = result.get("compression_ms", 0.0)
    t_roundtrip_ms = result.get("roundtrip_ms", 0.0)
    server_ms = result.get("total_server_ms", result.get("latency_ms", 0.0))
    payload_kb = result.get("payload_bytes", 0) // 1024
    total_local_perceived = t_cap_ms + t_enc_ms + t_roundtrip_ms

    print(f"[2/4] Turbo JPEG Compression ({payload_kb} KB, <35KB target) in {t_enc_ms:.2f} ms (<15ms target)")

    raw_resp = result.get("raw_response", "")
    coord = result.get("coordinate")
    action_type = result.get("action", "left_click")

    print(f"[3/4] Model Server Responded in {t_roundtrip_ms:.2f} ms (Server Processing: {server_ms:.2f} ms)")
    print(f"      Raw Generation: {raw_resp}")
    print(f"      Parsed Action:  {action_type} at {coord}")

    # 4. Optional Hardware Actuation
    if actuate and coord and capture_source == "win32":
        print("[4/4] Executing Physical Win32 Hardware Actuation...")
        try:
            target_pt = (int(round(coord[0])), int(round(coord[1])))
            valid_kinds = {k.value: k for k in ActionKind}
            kind = valid_kinds.get(action_type, ActionKind.LEFT_CLICK)
            computer = WindowsComputer()
            action = Action(
                kind=kind,
                coordinate=target_pt,
                metadata={"user_confirmed": True},
            )
            computer.execute(action, user_confirmed=True)
            print(f"      Successfully executed {kind.value} at native pixel {target_pt}!")
        except Exception as exc:
            print(f"      Hardware actuation encountered error: {exc}")
    else:
        print("[4/4] Physical Actuation Skipped (Dry-Run mode). Pass --actuate to move cursor.")

    # 5. Summary Telemetry
    print("\n" + "=" * 70)
    print("END-TO-END TELEMETRY SUMMARY")
    print("=" * 70)
    print(f"Frame source ({capture_source}): {t_cap_ms:.2f} ms")
    print(f"Client Encode:            {t_enc_ms:.2f} ms")
    print(f"Server Processing:        {server_ms:.2f} ms")
    print(f"WebSocket Roundtrip:      {t_roundtrip_ms:.2f} ms")
    print(f"Total Perceived Latency:  {total_local_perceived:.2f} ms (sub-15ms local target: {'PASS' if total_local_perceived < 15.0 else 'EVAL'})")
    print(f"Payload Size:             {payload_kb} KB")
    print(f"Predicted Action:         {raw_resp}")
    print("=" * 70)

    result["capture_ms"] = round(t_cap_ms, 2)
    result["capture_source"] = capture_source
    result["total_perceived_ms"] = round(total_local_perceived, 2)
    return result


def run_local_websocket_benchmark(
    steps: int = 3, instruction: str = "Click bottom search bar",
    *, frame_provider: Optional[Callable[[], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Measure WebSocket loopback with live capture or an explicit fixture."""
    import uvicorn
    from avcs.runtime.vla_server import app

    if steps < 1:
        raise ValueError("steps must be positive")
    results = []
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        local_ws_url = f"ws://127.0.0.1:{listener.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 5
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("Local benchmark server did not start")
                time.sleep(0.01)
            print(f"\n[LOCAL BENCHMARK] Persistent WebSocket Server listening on {local_ws_url}/ws/act")
            with VLAClient(server_url=local_ws_url, use_websocket=True) as client:
                test_live_step(instruction="Warmup connection", server_url=local_ws_url,
                               client=client, frame_provider=frame_provider)
                for step_idx in range(1, steps + 1):
                    print(f"\n--- [LIVE LOCAL STEP {step_idx}/{steps}] ---")
                    results.append(test_live_step(
                        instruction=instruction, server_url=local_ws_url,
                        client=client, frame_provider=frame_provider,
                    ))
        finally:
            server.should_exit = True
            thread.join(timeout=5)

    avg_roundtrip = float(np.mean([r["roundtrip_ms"] for r in results]))
    avg_server = float(np.mean([r.get("total_server_ms", r.get("latency_ms", 0.0)) for r in results]))
    avg_perceived = float(np.mean([r["total_perceived_ms"] for r in results]))
    capture_p95 = float(np.percentile([r["capture_ms"] for r in results], 95))
    capture_sources = sorted({r["capture_source"] for r in results})

    summary = {
        "steps": steps,
        "avg_roundtrip_ms": round(avg_roundtrip, 2),
        "avg_server_ms": round(avg_server, 2),
        "avg_perceived_ms": round(avg_perceived, 2),
        "capture_sources": capture_sources,
        "frame_ready_ms_p95": round(capture_p95, 2),
        "within_10_8ms_capture_envelope": capture_p95 <= 10.8 if capture_sources == ["win32"] else None,
        "token_pruning_wired": False,
    }
    print("\n" + "=" * 70)
    print("LIVE LOCAL CLOSED-LOOP BENCHMARK RESULTS")
    print("=" * 70)
    print(f"Average WebSocket Roundtrip:  {avg_roundtrip:.2f} ms")
    print(f"Average Server Processing:    {avg_server:.2f} ms")
    print(f"Average Perceived Latency:    {avg_perceived:.2f} ms")
    print(f"Frame Ready P95:              {capture_p95:.2f} ms ({', '.join(capture_sources)})")
    print(f"Token Pruning:                NOT WIRED (False by default)")
    print("=" * 70)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Live AVCS Closed-Loop Client (WebSocket + Turbo JPEG)")
    parser.add_argument("--instruction", type=str, default="Perform a left click on the taskbar search bar at the bottom")
    parser.add_argument("--actuate", action="store_true", help="Execute physical Win32 mouse/keyboard actions")
    parser.add_argument("--server-url", type=str, default=SERVER_URL, help="VLA model server URL")
    parser.add_argument("--local", action="store_true", help="Launch in-process local WebSocket server and prove live closed-loop latency")
    parser.add_argument("--http", action="store_true", help="Force legacy HTTP POST /act instead of persistent WebSocket")
    parser.add_argument("--steps", type=int, default=1, help="Number of closed-loop actuation steps")
    args = parser.parse_args()

    if args.local:
        run_local_websocket_benchmark(steps=max(1, args.steps), instruction=args.instruction)
        return

    use_websocket = not args.http

    if args.steps <= 1:
        test_live_step(
            instruction=args.instruction,
            actuate=args.actuate,
            server_url=args.server_url,
            use_websocket=use_websocket,
        )
    else:
        print(f"Starting multi-step closed-loop session ({args.steps} steps) over persistent connection...")
        with VLAClient(server_url=args.server_url, use_websocket=use_websocket) as client:
            for step_idx in range(1, args.steps + 1):
                print(f"\n--- [STEP {step_idx}/{args.steps}] ---")
                test_live_step(
                    instruction=args.instruction,
                    actuate=args.actuate,
                    server_url=args.server_url,
                    use_websocket=use_websocket,
                    client=client,
                )
                time.sleep(0.5)


if __name__ == "__main__":
    main()

