"""Cancellation during queue delivery must invalidate the removed proposal."""
import queue
import threading
import time
from collections import Counter
from unittest.mock import Mock

import numpy as np
import pytest

from avcs.runtime.vla_client import ContinuousVLAFrameStream


@pytest.mark.parametrize("cutoff", [True, False, "1", 1.5, -0.5, -1, float("nan"), float("inf")])
def test_cancel_rejects_invalid_cutoff_without_mutating_state(cutoff):
    stream = object.__new__(ContinuousVLAFrameStream)
    stream._latest_lock = threading.Lock()
    stream._sequence = 10
    stream._cancelled_through_seq = 0
    stream._pending_decision = (1, 1.0)
    with pytest.raises(ValueError, match="non-negative integer"):
        stream.cancel_pending(cutoff)
    assert stream._cancelled_through_seq == 0
    assert stream._pending_decision == (1, 1.0)


def test_cancel_during_dequeue_cannot_deliver_old_action():
    stream = object.__new__(ContinuousVLAFrameStream)
    stream._latest_lock = threading.Lock()
    stream._metadata_lock = threading.Lock()
    stream._stats_lock = threading.Lock()
    stream._error_lock = threading.Lock()
    stream._sequence = 2
    stream._cancelled_through_seq = 0
    stream._pending_decision = None
    stream._latest_capture = None
    stream._capture_now = threading.Event()
    stream._send_now = threading.Event()
    stream._stop = threading.Event()
    stream._metadata = {}
    stream._stats = Counter()
    stream._error = None
    stream._is_h264 = False
    stream._last_motor_completion = 0.0
    stream.max_action_age_ms = 10000
    stream._result_queue = queue.Queue()

    def item(seq):
        return {"seq": seq, "capture_monotonic": time.monotonic(),
                "response": {"action": "left_click", "resolve_before_next": True},
                "_source_jpeg": np.zeros((4, 4, 3), dtype=np.uint8)}

    old, fresh = item(1), item(2)
    # Model a consumer that already removed the item when cancellation runs.
    def dequeue(**kwargs):
        if not stream._cancelled_through_seq:
            stream.cancel_pending(1)
            return old
        return fresh

    stream._result_queue.get = Mock(side_effect=dequeue)
    stream._result_queue.get_nowait = Mock(side_effect=queue.Empty)
    result = stream.next_result(timeout=1)
    assert result["seq"] == 2
    assert stream._pending_decision[0] == 2
    assert stream._stats["responses_cancelled"] == 1
    assert stream.is_sequence_current(result["seq"])
    stream.cancel_pending(2)
    assert not stream.is_sequence_current(result["seq"])
    assert not stream.is_sequence_current(True)
    assert not stream.is_sequence_current(3)


def test_cancel_after_delivery_blocks_local_motor(monkeypatch, tmp_path):
    from avcs.runtime.vla_client import VLAClient
    from avcs_sdk import run_live_agent
    from avcs_sdk.rgb_capture import PureRGBFrameCapture

    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[8:45, 15:52] = 220
    stream = Mock(stats=Counter())
    stream.next_result.side_effect = lambda **kwargs: {
        "seq": 5, "frame": frame, "capture_monotonic": time.monotonic(),
        "response": {"action": "left_click", "coordinate": [16, 32],
                     "peak_probability": 0.96, "authorized": True},
    }
    # Initially current at consumption, revoked before the local action check.
    current_checks = iter([True])
    stream.is_sequence_current.side_effect = lambda seq: next(current_checks, False)
    motor = Mock()
    monkeypatch.setattr(VLAClient, "start_video_stream", lambda *a, **kw: stream)
    monkeypatch.setattr(run_live_agent, "HandMotor", lambda: motor)
    monkeypatch.setattr(run_live_agent, "is_kill_switch_pressed", lambda motor: (False, ""))
    monkeypatch.setattr(run_live_agent, "PureRGBFrameCapture",
                        lambda **kw: PureRGBFrameCapture(fixture_frame=frame))
    monkeypatch.setattr(run_live_agent, "ensure_windows_dpi_awareness", lambda: "fixture")
    run_live_agent.run_agent("Click the target", max_turns=1, continuous_video=True,
                             base_url="http://localhost:8000", granted_ops=["click"],
                             dry_run=False, overlay_dir=str(tmp_path))
    motor.click.assert_not_called()
    stream.record_motor_completion.assert_not_called()
