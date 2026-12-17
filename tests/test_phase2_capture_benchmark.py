from __future__ import annotations

import sys

import numpy as np
import pytest

import avcs.data.native_recorder as native_recorder


class SequenceCapture:
    def __init__(self, *, advance: bool = True) -> None:
        self.sequence = 0
        self.advance = advance
        self.closed = False
        self.timeouts = []

    def open(self):
        return self

    def grab_with_timestamp(self, timeout_s: float = 0.0):
        self.timeouts.append(timeout_s)
        if self.advance:
            self.sequence += 1
        return np.zeros((4, 4, 3), dtype=np.uint8), self.sequence, self.sequence

    def grab(self):
        return np.zeros((4, 4, 3), dtype=np.uint8)

    def close(self) -> None:
        self.closed = True


class PollCapture(SequenceCapture):
    grab_with_timestamp = None


class RegressingCapture(SequenceCapture):
    def grab_with_timestamp(self, timeout_s: float = 0.0):
        del timeout_s
        self.sequence -= 1
        return np.zeros((4, 4, 3), dtype=np.uint8), self.sequence, self.sequence


class InvalidSequenceCapture(SequenceCapture):
    def grab_with_timestamp(self, timeout_s: float = 0.0):
        del timeout_s
        return np.zeros((4, 4, 3), dtype=np.uint8), 0, None


class RawSequenceCapture(SequenceCapture):
    def __init__(self) -> None:
        super().__init__()
        self.rgb_calls = 0
        self.raw_calls = 0

    def grab_with_timestamp(self, timeout_s: float = 0.0):
        self.rgb_calls += 1
        return super().grab_with_timestamp(timeout_s)

    def grab_raw_with_timestamp(self, timeout_s: float = 0.0, *, last_seq: int = -1):
        del last_seq
        self.raw_calls += 1
        self.timeouts.append(timeout_s)
        self.sequence += 1
        return np.zeros((4, 4, 4), dtype=np.uint8), self.sequence, self.sequence, "bgra"


def test_sequence_backend_reports_verified_frames_cpu_and_no_event_sync(tmp_path):
    capture = SequenceCapture()
    result = native_recorder.run_capture_only_benchmark(
        duration_s=0.1, target_fps=100, capture_adapter=capture, backend_name="dxgi",
    )
    assert result["capture_backend"] == "dxgi"
    assert result["capture_samples"] > 0
    assert result["fresh_frame_count"] == result["capture_samples"]
    assert result["fresh_frame_rate_fps"] > 0
    assert result["fresh_frame_measurement"] == "backend_sequence"
    assert result["cpu_overhead_pct_total_capacity"] >= 0
    assert result["event_sync_measured"] is False
    assert result["event_sync_status"] == "not_measured_capture_only_no_input_listener"
    assert result["dataset_written"] is False
    assert result["user_input_sent"] is False
    assert capture.closed
    assert list(tmp_path.iterdir()) == []


def test_capture_only_benchmark_uses_raw_sequence_path_when_available():
    capture = RawSequenceCapture()
    result = native_recorder.run_capture_only_benchmark(
        duration_s=0.1, target_fps=50, capture_adapter=capture, backend_name="wgc",
    )

    assert capture.raw_calls == result["capture_samples"] + 1  # includes warm-up
    assert capture.rgb_calls == 0
    assert result["fresh_frame_count"] == result["capture_samples"]
    assert result["dataset_written"] is False
    assert result["user_input_sent"] is False


def test_capture_only_benchmark_reuses_buffer_provider_when_supported():
    class PooledRawSequenceCapture(SequenceCapture):
        def __init__(self) -> None:
            super().__init__()
            self.provided_buffers: list[np.ndarray] = []

        def grab_raw_with_timestamp(
            self,
            timeout_s: float = 0.0,
            *,
            last_seq: int = -1,
            buffer_provider=None,
        ):
            del timeout_s, last_seq
            self.sequence += 1
            assert buffer_provider is not None
            buf = buffer_provider((4, 4, 4), np.uint8)
            self.provided_buffers.append(buf)
            return buf, self.sequence, self.sequence, "bgra"

    capture = PooledRawSequenceCapture()
    result = native_recorder.run_capture_only_benchmark(
        duration_s=0.1, target_fps=50, capture_adapter=capture, backend_name="wgc",
    )

    assert len(capture.provided_buffers) == result["capture_samples"] + 1
    first = capture.provided_buffers[0]
    assert all(buf is first for buf in capture.provided_buffers)


def test_repeated_sequence_is_not_counted_as_fresh_frame():
    capture = SequenceCapture(advance=False)
    result = native_recorder.run_capture_only_benchmark(
        duration_s=0.1, target_fps=50, capture_adapter=capture, backend_name="wgc",
    )
    assert result["capture_samples"] > 0
    assert result["fresh_frame_count"] == 0
    assert result["duplicate_frame_samples"] == result["capture_samples"]
    assert result["fresh_frame_rate_fps"] == 0


def test_wgc_benchmark_caps_static_poll_rate_at_50hz():
    capture = SequenceCapture()
    result = native_recorder.run_capture_only_benchmark(
        duration_s=0.1, target_fps=240, capture_adapter=capture, backend_name="wgc",
    )

    assert result["target_poll_fps"] == 240
    assert result["effective_max_poll_fps"] == 50
    assert all(timeout >= 0.020 for timeout in capture.timeouts[1:])


def test_regressing_sequence_is_not_counted_as_fresh_and_is_reported():
    capture = RegressingCapture()
    result = native_recorder.run_capture_only_benchmark(
        duration_s=0.1, target_fps=50, capture_adapter=capture, backend_name="wgc",
    )
    assert result["fresh_frame_count"] == 0
    assert result["invalid_sequence_samples"] == result["capture_samples"]
    assert capture.closed


def test_non_integer_initial_sequence_fails_closed_and_closes_capture():
    capture = InvalidSequenceCapture()
    with pytest.raises(RuntimeError, match="non-integer frame sequence"):
        native_recorder.run_capture_only_benchmark(
            duration_s=0.1, capture_adapter=capture, backend_name="wgc",
        )
    assert capture.closed


def test_poll_only_backend_does_not_claim_verified_fresh_frame_rate():
    capture = PollCapture()
    result = native_recorder.run_capture_only_benchmark(
        duration_s=0.1, target_fps=50, capture_adapter=capture, backend_name="mss",
    )
    assert result["capture_samples"] > 0
    assert result["capture_sample_rate_fps"] > 0
    assert result["fresh_frame_count"] is None
    assert result["fresh_frame_rate_fps"] is None
    assert result["fresh_frame_measurement"] == "unavailable_backend_has_no_frame_sequence"


def test_synthetic_capture_is_closed_and_refused():
    capture = SequenceCapture()
    with pytest.raises(RuntimeError, match="Synthetic capture is not valid"):
        native_recorder.run_capture_only_benchmark(
            duration_s=0.1, capture_adapter=capture, backend_name="synthetic",
        )
    assert capture.closed


@pytest.mark.parametrize("duration", [0.0, -1.0, 0.05, float("nan"), float("inf")])
def test_invalid_duration_is_refused_before_opening_capture(duration):
    capture = SequenceCapture()
    with pytest.raises(ValueError, match="duration must be finite"):
        native_recorder.run_capture_only_benchmark(
            duration_s=duration, capture_adapter=capture, backend_name="dxgi",
        )
    assert capture.closed is False


def test_non_windows_without_injected_capture_refuses_without_starting(monkeypatch):
    monkeypatch.setattr(native_recorder.sys, "platform", "linux")
    with pytest.raises(RuntimeError, match="requires Windows"):
        native_recorder.run_capture_only_benchmark(duration_s=1)


def test_cli_capture_benchmark_prints_metrics_without_recording(monkeypatch, capsys):
    calls = []
    result = {
        "capture_backend": "dxgi", "capture_samples": 10, "capture_errors": 0,
        "invalid_sequence_samples": 0,
        "cpu_metric_reliable": True, "event_sync_measured": False,
        "dataset_written": False, "user_input_sent": False,
    }

    def fake_benchmark(**kwargs):
        calls.append(kwargs)
        return result

    monkeypatch.setattr(native_recorder, "run_capture_only_benchmark", fake_benchmark)
    monkeypatch.setattr(sys, "argv", [
        "native_recorder", "--capture-benchmark", "--backend", "dxgi", "--benchmark-duration", "10",
    ])
    native_recorder.main()
    output = capsys.readouterr().out
    assert output.startswith("PHASE2-CAPTURE-BENCHMARK: ")
    assert '"event_sync_measured": false' in output
    assert calls == [{"backend": "dxgi", "duration_s": 10.0, "target_fps": 240.0}]


def test_cli_capture_benchmark_fails_when_sequence_backend_never_refreshes(monkeypatch):
    result = {
        "capture_backend": "wgc", "capture_samples": 20, "capture_errors": 0,
        "invalid_sequence_samples": 0, "fresh_frame_count": 0,
        "cpu_metric_reliable": True,
    }
    monkeypatch.setattr(native_recorder, "run_capture_only_benchmark", lambda **kwargs: result)
    monkeypatch.setattr(sys, "argv", ["native_recorder", "--capture-benchmark", "--backend", "wgc"])
    with pytest.raises(SystemExit) as exc:
        native_recorder.main()
    assert exc.value.code == 2


def test_wgc_wait_returns_on_new_frame_without_event_clear_race():
    import threading
    import time

    adapter = native_recorder._WGCCaptureAdapter()
    adapter._latest = np.zeros((2, 2, 3), dtype=np.uint8)
    adapter._latest_ns = 100
    adapter._frame_seq = 1
    adapter._last_grabbed_seq = 1

    def deliver_frame():
        time.sleep(0.01)
        with adapter._frame_changed:
            adapter._latest = np.ones((2, 2, 3), dtype=np.uint8)
            adapter._latest_ns = 200
            adapter._frame_seq = 2
            adapter._frame_changed.notify_all()

    producer = threading.Thread(target=deliver_frame)
    producer.start()
    adapter._thread = producer  # Avoid opening Windows capture in this synchronization test.
    rgb, captured_ns, sequence = adapter.grab_with_timestamp(timeout_s=0.5)
    producer.join(timeout=1)

    assert not producer.is_alive()
    assert sequence == 2
    assert captured_ns == 200
    assert np.all(rgb == 1)
