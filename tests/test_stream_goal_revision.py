"""Control messages must supersede an in-flight H.264 action proposal."""
import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient

from avcs.runtime import vla_server
from avcs.runtime.video_stream import H264StreamEncoder, pack_h264_packet


@pytest.mark.parametrize("instructions", [["new goal"], ["new goal", "old goal"]])
def test_config_supersedes_inflight_action(monkeypatch, instructions):
    entered = threading.Event()
    release = threading.Event()

    def infer(*args):
        entered.set()
        assert release.wait(5), "test did not release inference"
        return {"action": "left_click", "coordinate": [12, 12],
                "peak_probability": 0.99, "authorized": True}

    monkeypatch.setattr(vla_server, "_custom_inference_handler", infer)
    monkeypatch.setattr(vla_server, "_fast_engine", None)
    monkeypatch.setattr(vla_server, "get_api_key", lambda: None)
    with H264StreamEncoder(64, 64, codec="libx264rgb") as encoder:
        nal, _ = encoder.encode_frame(np.zeros((64, 64, 3), dtype=np.uint8))
        with TestClient(vla_server.app).websocket_connect("/ws/stream?instruction=old%20goal") as ws:
            try:
                ws.send_bytes(pack_h264_packet(nal, {"seq": 1, "h264_seq": 1}))
                assert entered.wait(5)
                for instruction in instructions:
                    ws.send_json({"type": "config", "instruction": instruction})
                    assert ws.receive_json()["status"] == "configured"
            finally:
                release.set()
            response = ws.receive_json()
            assert response["seq"] == 1
            assert response["action"] == "wait"
            assert response["authorized"] is False
            assert response.get("coordinate") is None
            assert not response.get("resolve_before_next")


def test_stop_invalidates_inflight_and_requires_explicit_resume(monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    calls = []

    def infer(image, instruction, *args):
        calls.append(instruction)
        entered.set()
        assert release.wait(5)
        return {"action": "left_click", "coordinate": [12, 12],
                "peak_probability": 0.99, "authorized": True}

    monkeypatch.setattr(vla_server, "_custom_inference_handler", infer)
    monkeypatch.setattr(vla_server, "_fast_engine", None)
    monkeypatch.setattr(vla_server, "get_api_key", lambda: None)
    with H264StreamEncoder(64, 64, codec="libx264rgb") as encoder:
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        with TestClient(vla_server.app).websocket_connect("/ws/stream") as ws:
            def send(seq):
                nal, _ = encoder.encode_frame(frame)
                ws.send_bytes(pack_h264_packet(nal, {"seq": seq, "h264_seq": seq,
                                                     "instruction": "old goal"}))

            try:
                send(1)
                assert entered.wait(5)
                ws.send_json({"type": "stop"})
                assert ws.receive_json()["status"] == "stopped"
            finally:
                release.set()
            stale = ws.receive_json()
            assert stale["action"] == "wait" and stale["authorized"] is False
            ws.send_json({"type": "config", "width": 64})
            assert ws.receive_json()["status"] == "configured"
            send(2)
            assert ws.receive_json()["status"] == "stopped"
            assert len(calls) == 1
            ws.send_json({"type": "config", "instruction": "old goal"})
            assert ws.receive_json()["status"] == "configured"
            send(3)
            assert ws.receive_json()["action"] == "left_click"
            assert len(calls) == 2
