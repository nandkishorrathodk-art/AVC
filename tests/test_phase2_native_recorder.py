"""Unit & integration tests for Phase 2 Zero-Lag Windows Native Recorder."""
from __future__ import annotations

import json
from pathlib import Path
import queue
import sys
import time

import numpy as np
import pytest

from avcs.data.lerobot_v3 import QADoctor, load_lerobot_v3_shards
from avcs.data.native_recorder import (
    ACTION_DOUBLE_CLICK,
    ACTION_DRAG,
    ACTION_HOTKEY,
    ACTION_LEFT_CLICK,
    ACTION_RIGHT_CLICK,
    ACTION_SCROLL,
    ACTION_STOP,
    ACTION_TYPE,
    PreActionFrameRingBuffer,
    RawInputActionAssembler,
    RawInputEvent,
    RecorderConfig,
    ZeroLagWindowsRecorder,
    run_recorder_smoke_test,
    select_capture_backend,
    minimize_console_for_recording,
    restore_console_after_recording,
)
import avcs.data.native_recorder as native_recorder
from avcs.runtime.capture_adapter import DisplayGeometry, InteractiveSyntheticCaptureAdapter


def test_minimize_terminal_completes_before_recording_frame_delay(monkeypatch):
    from types import SimpleNamespace

    calls = []
    fake_windll = SimpleNamespace(
        kernel32=SimpleNamespace(GetConsoleWindow=lambda: 1234),
        user32=SimpleNamespace(
            ShowWindow=lambda hwnd, command: calls.append(("show", hwnd, command)),
            IsIconic=lambda hwnd: calls.append(("is_iconic", hwnd)) or True,
        ),
    )
    monkeypatch.setattr(native_recorder.sys, "platform", "win32")
    monkeypatch.setattr(native_recorder.ctypes, "windll", fake_windll, raising=False)
    monkeypatch.setattr(native_recorder.time, "sleep", lambda delay: calls.append(("settle", delay)))

    hwnd = minimize_console_for_recording()
    assert hwnd == 1234
    assert calls == [("show", 1234, 6), ("settle", 0.25), ("is_iconic", 1234)]

    restore_console_after_recording(hwnd)
    assert calls[-1] == ("show", 1234, 9)


def test_minimize_terminal_refuses_to_start_if_window_remains_visible(monkeypatch):
    from types import SimpleNamespace

    fake_windll = SimpleNamespace(
        kernel32=SimpleNamespace(GetConsoleWindow=lambda: 1234),
        user32=SimpleNamespace(ShowWindow=lambda *_: None, IsIconic=lambda _hwnd: False),
    )
    monkeypatch.setattr(native_recorder.sys, "platform", "win32")
    monkeypatch.setattr(native_recorder.ctypes, "windll", fake_windll, raising=False)
    monkeypatch.setattr(native_recorder.time, "sleep", lambda _delay: None)

    with pytest.raises(RuntimeError, match="did not reach minimized state.*recording was not started"):
        minimize_console_for_recording()


def test_recorder_default_matches_strict_phase2_gate2_sync_target():
    cfg = RecorderConfig()
    assert cfg.target_fps == 240.0
    assert cfg.max_sync_target_ms == 5.0
    assert native_recorder._gate2_sync_passed({"pass_rate": 1.0, "sync_within_5ms": True})
    assert not native_recorder._gate2_sync_passed({"pass_rate": 1.0, "sync_within_5ms": False})
    assert not native_recorder._gate2_sync_passed({"pass_rate": 0.9, "sync_within_5ms": True})


def test_recorder_cli_returns_failure_when_episode_sync_gate_is_missed(monkeypatch, tmp_path):
    calls = []

    class FakeRecorder:
        backend_name = "test"

        def __init__(self, _config):
            pass

        def record_session(self, **_kwargs):
            return {
                "qa_report": {"pass_rate": 0.0, "p95_sync_error_ms": 7.2, "sync_within_5ms": False},
                "shard_info": {"format": "parquet+mp4"},
                "capture_backend": "test",
                "capture_fps": 60.0,
                "raw_events_received": 1,
                "cleaned_step_count": 1,
                "atomic_p95_sync_ms": 7.2,
                "frame_age_p95_ms": 7.2,
                "cpu_overhead_pct_total_capacity": 1.0,
            }

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(native_recorder, "ZeroLagWindowsRecorder", FakeRecorder)
    monkeypatch.setattr(sys, "argv", ["native_recorder", "--record", "--output", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        native_recorder.main()
    assert exc.value.code == 2
    assert calls == ["closed"]


def test_recorder_auto_backend_fails_closed_instead_of_recording_synthetic(monkeypatch, tmp_path):
    calls = []

    class SyntheticFallbackRecorder:
        backend_name = "synthetic"

        def __init__(self, _config):
            pass

        def record_session(self, **_kwargs):
            pytest.fail("auto backend must not record a synthetic fallback")

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(native_recorder, "ZeroLagWindowsRecorder", SyntheticFallbackRecorder)
    monkeypatch.setattr(sys, "argv", ["native_recorder", "--record", "--backend", "auto", "--output", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        native_recorder.main()
    assert exc.value.code == 2
    assert calls == ["closed"]


def test_recorder_auto_backend_opens_native_adapter_once(monkeypatch):
    from avcs.data.native_recorder import ZeroLagWindowsRecorder

    class CountingAdapter:
        def __init__(self):
            self.open_calls = 0

        def open(self):
            self.open_calls += 1
            return self

        def get_geometry(self):
            return DisplayGeometry(0, 0, 64, 64, 1.0, True)

        def close(self):
            pass

        def supported_modes(self):
            return ["test"]

    adapter = CountingAdapter()
    monkeypatch.setattr(
        native_recorder,
        "select_capture_backend",
        lambda backend: ("wgc", adapter.open()) if backend == "auto" else pytest.fail("unexpected backend"),
    )
    recorder = ZeroLagWindowsRecorder(RecorderConfig(backend="auto"), use_os_raw_input=False)
    try:
        assert recorder.backend_name == "wgc"
        assert adapter.open_calls == 1
    finally:
        recorder.close()


def test_minimize_terminal_happens_before_first_recorded_frame(monkeypatch, tmp_path):
    """CLI ordering guarantees the console is minimized before record_session captures Frame 0."""
    calls = []

    class FakeRecorder:
        backend_name = "test"

        def __init__(self, _config):
            calls.append("recorder_ready")

        def record_session(self, **_kwargs):
            calls.append("frame_0")
            return {
                "qa_report": {"pass_rate": 1.0, "p95_sync_error_ms": 0.0, "sync_within_25ms": True,
                              "sync_within_5ms": True},
                "shard_info": {"format": "jsonl"},
                "capture_backend": "test",
                "capture_fps": 60.0,
                "raw_events_received": 0,
                "cleaned_step_count": 0,
                "atomic_p95_sync_ms": 0.0,
                "frame_age_p95_ms": 0.0,
                "cpu_overhead_pct_total_capacity": 1.0,
            }

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(native_recorder.sys, "platform", "win32")
    monkeypatch.setattr(native_recorder, "ZeroLagWindowsRecorder", FakeRecorder)
    monkeypatch.setattr(native_recorder, "minimize_console_for_recording", lambda: calls.append("minimized") or 1234)
    monkeypatch.setattr(native_recorder, "restore_console_after_recording", lambda hwnd: calls.append(("restored", hwnd)))
    monkeypatch.setattr(sys, "argv", ["native_recorder", "--record", "--minimize-terminal", "--output", str(tmp_path)])

    native_recorder.main()

    assert calls.index("minimized") < calls.index("recorder_ready") < calls.index("frame_0")
    assert calls[-2:] == ["closed", ("restored", 1234)]


def test_minimize_terminal_fails_closed_if_console_handle_missing(monkeypatch):
    from types import SimpleNamespace

    fake_windll = SimpleNamespace(
        kernel32=SimpleNamespace(GetConsoleWindow=lambda: 0),
        user32=SimpleNamespace(ShowWindow=lambda *_: pytest.fail("must not attempt to minimize a null window")),
    )
    monkeypatch.setattr(native_recorder.sys, "platform", "win32")
    monkeypatch.setattr(native_recorder.ctypes, "windll", fake_windll, raising=False)
    with pytest.raises(RuntimeError, match="recording was not started"):
        minimize_console_for_recording()


def test_ring_buffer_binds_strictly_pre_action_frame_and_monotonic_ns():
    """Verifies PreActionFrameRingBuffer never binds post-action frames (<2ms margin) and stays monotonic."""
    ring = PreActionFrameRingBuffer(capacity=16, jpeg_quality=80)
    f1 = ring.push_frame(np.full((64, 64, 3), 30, dtype=np.uint8), present_ns=10_000_000)
    f2 = ring.push_frame(np.full((64, 64, 3), 90, dtype=np.uint8), present_ns=15_000_000)
    f3 = ring.push_frame(np.full((64, 64, 3), 180, dtype=np.uint8), present_ns=20_000_000)

    assert f1.present_ns < f2.present_ns < f3.present_ns

    # Action at 16.5ms must bind to f1 (10ms), NOT f2 (15ms -> 1.5ms margin < 2ms)
    bound_early = ring.bind_pre_action_frame(16_500_000, min_margin_ns=2_000_000)
    assert bound_early is not None and bound_early.seq == f1.seq

    # Action at 18.0ms cleanly binds to f2 (15ms -> 3.0ms margin >= 2ms)
    bound_exact = ring.bind_pre_action_frame(18_000_000, min_margin_ns=2_000_000)
    assert bound_exact is not None and bound_exact.seq == f2.seq

    # Action before any frame + 2ms returns None (fail-closed)
    assert ring.bind_pre_action_frame(11_000_000, min_margin_ns=2_000_000) is None


def test_raw_input_assembler_emits_canonical_actions_and_drag_trajectory():
    """Verifies clicks, double-clicks, drags, scrolls, hotkeys, and typing assemble cleanly."""
    ring = PreActionFrameRingBuffer(capacity=32)
    base = 100_000_000
    for i in range(6):
        ring.push_frame(np.full((120, 200, 3), 20 + i * 25, dtype=np.uint8), present_ns=base + i * 20_000_000)

    cfg = RecorderConfig(task_instruction="Test task", min_drag_px=12.0, min_move_px=20.0)
    geo = DisplayGeometry(0, 0, 1000, 500, 1.0, True)
    asm = RawInputActionAssembler(episode_id="ep_asm", geometry=geo, ring_buffer=ring, config=cfg)

    # Single click -> double click -> drag -> scroll -> typing -> hotkey -> stop
    events = [
        RawInputEvent(base + 15_000_000, "left_down", screen_xy=(100, 100)),
        RawInputEvent(base + 18_000_000, "left_up", screen_xy=(101, 100)),
        RawInputEvent(base + 30_000_000, "left_down", screen_xy=(101, 100)),
        RawInputEvent(base + 34_000_000, "left_up", screen_xy=(101, 100)),
        RawInputEvent(base + 50_000_000, "right_down", screen_xy=(250, 200)),
        RawInputEvent(base + 60_000_000, "left_down", screen_xy=(300, 250)),
        RawInputEvent(base + 65_000_000, "mouse_move", screen_xy=(400, 250)),
        RawInputEvent(base + 70_000_000, "left_up", screen_xy=(500, 250)),
        RawInputEvent(base + 82_000_000, "wheel", screen_xy=(500, 250), wheel_delta=(0.0, -1.0)),
        RawInputEvent(base + 92_000_000, "key_down", vk_code=ord("A"), char="a"),
        RawInputEvent(base + 96_000_000, "key_down", vk_code=ord("Z"), modifiers=("ctrl",)),
        RawInputEvent(base + 108_000_000, "stop", screen_xy=(500, 250)),
    ]
    for ev in events:
        asm.process_event(ev)

    kinds = [s.action_kind for s in asm.steps]
    assert kinds == [
        ACTION_LEFT_CLICK,
        ACTION_DOUBLE_CLICK,
        ACTION_RIGHT_CLICK,
        ACTION_DRAG,
        ACTION_SCROLL,
        ACTION_TYPE,
        ACTION_HOTKEY,
        ACTION_STOP,
    ]
    drag_step = asm.steps[3]
    assert len(drag_step.drag_trajectory_xy) == 3
    assert asm.steps[6].typed_text == "ctrl+z"
    qa = QADoctor.validate_episode(asm.steps)
    assert qa["valid"], f"QADoctor failed: {qa}"


def test_smoke_recorder_exports_clean_lerobot_v3_shards_and_manifest(tmp_path):
    """End-to-end deterministic ZeroLagWindowsRecorder run -> Cleaner -> QADoctor -> shard roundtrip."""
    out_dir = tmp_path / "phase2_smoke"
    res = run_recorder_smoke_test(output_dir=out_dir)

    assert res["capture_backend"] == "synthetic"
    assert res["qa_report"]["pass_rate"] == 1.0
    assert res["process_cpu_s"] >= 0.0
    assert res["logical_cpu_count"] >= 1
    assert np.isfinite(res["cpu_overhead_pct_total_capacity"])
    assert res["cpu_measurement_window_s"] < 5.0
    assert res["cpu_metric_reliable"] is False
    assert res["atomic_p95_sync_ms"] < 35.0
    assert res["capture_fps"] >= 30.0
    assert res["cleaned_step_count"] >= 4
    assert res["reloaded_episodes"] == 1
    assert res["reloaded_steps"] == res["cleaned_step_count"]
    assert len(res["audit_files"]) >= 1

    manifest = json.loads((out_dir / "meta" / "recording_manifest.json").read_text(encoding="utf-8"))
    assert manifest["zero_title_pure_rgb"] is True
    assert manifest["cpu_metric_reliable"] is (manifest["cpu_measurement_window_s"] >= 5.0)
    assert manifest["qa_report"]["pass_rate"] == 1.0

    reloaded = load_lerobot_v3_shards(out_dir)
    strict_audit = QADoctor.audit_dataset(reloaded, max_p95_sync_error_ms=5.0)
    assert strict_audit["pass_rate"] == 1.0
    assert strict_audit["sync_within_5ms"] is True


def test_native_recorder_linux_import_safety_and_backend_fallback(monkeypatch):
    """Ensures select_capture_backend falls back cleanly to synthetic on non-Windows without win32 calls."""
    monkeypatch.setattr(sys, "platform", "linux")
    name, adp = select_capture_backend("auto", width=320, height=200)
    assert name == "synthetic"
    frame = adp.grab()
    assert frame.shape == (200, 320, 3)
    adp.close()


def test_win_key_mapping_and_non_overwriting_shards(tmp_path):
    """Verifies Win-key/OEM mapping and auto-incrementing shard filenames without overwriting."""
    from avcs.data.native_recorder import _vk_to_label_and_char

    assert _vk_to_label_and_char(0x5B, ()) == (True, "win", "")
    assert _vk_to_label_and_char(0xBE, ()) == (False, "", ".")

    out_dir = tmp_path / "append_shards"
    r1 = run_recorder_smoke_test(output_dir=out_dir, episode_id="ep_first")
    r2 = run_recorder_smoke_test(output_dir=out_dir, episode_id="ep_second")
    r3 = run_recorder_smoke_test(output_dir=out_dir, episode_id="ep_third")
    reloaded = load_lerobot_v3_shards(out_dir)
    assert len(reloaded) == 3
    assert r1["shard_info"]["shards"][0] != r2["shard_info"]["shards"][0]
    manifest = json.loads((out_dir / "meta" / "recording_manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_schema_version"] == 2
    assert manifest["dataset_episode_count"] == 3
    assert manifest["dataset_step_count"] == sum(
        item["cleaned_step_count"] for item in (r1, r2, r3)
    )
    assert {row["episode_id"] for row in manifest["episode_records"]} == {
        "ep_first", "ep_second", "ep_third"
    }
    assert all("episode_records" not in row for row in manifest["episode_records"])
    assert manifest["dataset_gate2_sync_pass"] is True

    # Verify true LeRobot v3.0 parquet+mp4 separation when cv2 & pyarrow are available
    try:
        import pyarrow.parquet as pq
        import cv2  # noqa: F401
    except Exception:
        return

    assert r1["shard_info"]["format"] == "parquet+mp4"
    assert len(r1["shard_info"]["videos"]) == 1
    assert Path(r1["shard_info"]["videos"][0]).is_file()
    tbl = pq.read_table(r1["shard_info"]["shards"][0])
    assert "image_b64" not in tbl.column_names
    assert "video_relpath" in tbl.column_names
    assert all(len(step.image_bytes) > 0 for step in reloaded[0])


def test_grounding_dataset_ingests_lerobot_v3_mp4_shards(tmp_path):
    """Verifies kaggle.train_vla_gui_actor.GroundingDataset ingests LeRobot v3 parquet+mp4 recordings."""
    import copy
    import importlib.util
    from avcs.data.lerobot_v3 import save_lerobot_v3_shards

    rec_dir = tmp_path / "recordings" / "session_a"
    smoke = run_recorder_smoke_test(output_dir=rec_dir, episode_id="ep_train_vla")
    bad_episode = copy.deepcopy(smoke["steps"])
    for step in bad_episode:
        step.episode_id = "ep_bad_sync"
        # 8ms is valid under the old 25ms diagnostic budget but must be
        # quarantined before Stage 2 because it misses the roadmap's <5ms gate.
        step.frame_present_ns -= 8_000_000
        step.frame_verified_ns = 0
    save_lerobot_v3_shards([bad_episode], rec_dir, start_file_index=1)

    train_path = Path(__file__).resolve().parent.parent / "kaggle" / "train_vla_gui_actor.py"
    spec = importlib.util.spec_from_file_location("train_vla_gui_actor", train_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ds = mod.GroundingDataset(
        dataset_paths=[str(tmp_path / "recordings")],
        dataset_source="lerobot_v3",
        max_samples=100,
        allow_synthetic_fallback=False,
    )
    assert len(ds) >= 3
    assert ds.sync_filtered_episode_count == 1
    sample0 = ds[0]
    assert sample0["image"].shape[0] == 3
    assert "target_action" in sample0 and "target_coord" in sample0


def test_enable_windows_dpi_awareness_linux_safe(monkeypatch):
    """Ensures _enable_windows_dpi_awareness safely returns 1.0 on non-Windows without touching windll."""
    from avcs.data.native_recorder import _enable_windows_dpi_awareness

    monkeypatch.setattr(sys, "platform", "linux")
    assert _enable_windows_dpi_awareness() == 1.0


def test_click_hold_and_typing_burst_preserve_pre_action_onset_sync():
    """Ensures long mouse holds & >300ms typing bursts do not inflate QADoctor sync error."""
    from avcs.data.lerobot_v3 import TrajectoryCleaner

    ring = PreActionFrameRingBuffer(capacity=16)
    base = 1_000_000_000
    ring.push_frame(np.full((64, 64, 3), 20, dtype=np.uint8), present_ns=base)
    ring.push_frame(np.full((64, 64, 3), 40, dtype=np.uint8), present_ns=base + 300_000_000)

    cfg = RecorderConfig(task_instruction="Hold click then type", min_drag_px=25.0)
    geo = DisplayGeometry(0, 0, 1000, 500, 1.0, True)
    asm = RawInputActionAssembler(episode_id="ep_onset", geometry=geo, ring_buffer=ring, config=cfg)

    # 1. Human holds left mouse button for 230ms (left_down @ +3ms, left_up @ +233ms)
    asm.process_event(RawInputEvent(base + 3_000_000, "left_down", screen_xy=(100, 100)))
    asm.process_event(RawInputEvent(base + 233_000_000, "left_up", screen_xy=(101, 100)))

    # 2. Multi-char typing burst spanning 600ms total (<200ms between consecutive keys)
    for k_idx, ch in enumerate("hello"):
        asm.process_event(
            RawInputEvent(base + 303_000_000 + k_idx * 150_000_000, "key_down", vk_code=ord(ch.upper()), char=ch)
        )

    cleaned = TrajectoryCleaner.clean_trajectory(asm.steps)
    assert [s.action_kind for s in cleaned] == [ACTION_LEFT_CLICK, ACTION_TYPE]
    assert cleaned[1].typed_text == "hello"

    qa_strict = QADoctor.validate_episode(cleaned, max_p95_sync_error_ms=5.0)
    assert qa_strict["valid"], f"Expected strict <5ms sync pass, got: {qa_strict}"
    assert qa_strict["sync_within_5ms"] is True
    assert qa_strict["p95_sync_error_ms"] < 5.0

    # Verify QADoctor catches real >5ms sync violations when enforced
    stale_ring = PreActionFrameRingBuffer(capacity=8)
    stale_ring.push_frame(np.full((64, 64, 3), 20, dtype=np.uint8), present_ns=base)
    stale_asm = RawInputActionAssembler(episode_id="ep_stale", geometry=geo, ring_buffer=stale_ring, config=cfg)
    stale_asm.process_event(RawInputEvent(base + 40_000_000, "right_down", screen_xy=(100, 100)))
    qa_honest = QADoctor.validate_episode(stale_asm.steps)
    assert qa_honest["sync_within_5ms"] is False
    qa_enforced = QADoctor.validate_episode(stale_asm.steps, max_p95_sync_error_ms=5.0)
    assert qa_enforced["valid"] is False
    assert any("exceeds 5.00ms budget" in msg for msg in qa_enforced["issues"])


def test_exact_type_text_payload_survives_lerobot_v3_roundtrip(tmp_path):
    """Typing payload is stored verbatim in the LeRobot v3 data shard and reloads unchanged."""
    from avcs.data.lerobot_v3 import TrajectoryCleaner, save_lerobot_v3_shards

    exact_text = "Hello, World! 42: /tmp/file.txt"
    ring = PreActionFrameRingBuffer(capacity=8)
    base = 3_000_000_000
    ring.push_frame(np.full((32, 48, 3), 80, dtype=np.uint8), present_ns=base)
    asm = RawInputActionAssembler(
        episode_id="ep_exact_text",
        geometry=DisplayGeometry(0, 0, 48, 32, 1.0, True),
        ring_buffer=ring,
        config=RecorderConfig(task_instruction="Type exact text"),
    )
    for index, char in enumerate(exact_text):
        asm.process_event(
            RawInputEvent(
                base + 3_000_000 + index * 10_000_000,
                "key_down",
                vk_code=ord(char.upper()) if char.isalpha() else ord(char) if char.isdigit() else 0,
                char=char,
            )
        )

    cleaned = TrajectoryCleaner.clean_trajectory(asm.steps)
    assert len(cleaned) == 1
    assert cleaned[0].action_kind == ACTION_TYPE
    assert cleaned[0].typed_text == exact_text

    out_dir = tmp_path / "exact_type_text"
    save_lerobot_v3_shards([cleaned], out_dir, video_mp4=False)
    reloaded = load_lerobot_v3_shards(out_dir)
    assert len(reloaded) == 1 and len(reloaded[0]) == 1
    assert reloaded[0][0].typed_text == exact_text

    shard_path = next((out_dir / "data").rglob("*.parquet"), None)
    if shard_path is None:
        row = json.loads(next((out_dir / "data").rglob("*.jsonl")).read_text(encoding="utf-8"))
    else:
        import pyarrow.parquet as pq

        row = pq.read_table(shard_path).to_pylist()[0]
    assert row["typed_text"] == exact_text


def test_sync_p95_uses_conservative_nearest_rank_for_short_episodes():
    from avcs.data.lerobot_v3 import LeRobotV3TrajectoryEpisode

    delays_ms = [2, 2, 3, 3, 4, 8]
    steps = [
        LeRobotV3TrajectoryEpisode(
            episode_id="short-tail",
            step_index=i,
            video_frame_index=i,
            frame_present_ns=i * 20_000_000,
            action_event_ns=i * 20_000_000 + delay * 1_000_000,
            screen_width=1920,
            screen_height=1080,
            action_kind=ACTION_LEFT_CLICK,
        )
        for i, delay in enumerate(delays_ms)
    ]

    report = QADoctor.validate_episode(steps, max_p95_sync_error_ms=5.0)
    assert report["p95_sync_error_ms"] == 8.0
    assert report["valid"] is False
    assert report["sync_within_5ms"] is False

    dataset_report = QADoctor.audit_dataset([steps], max_p95_sync_error_ms=5.0)
    assert dataset_report["p95_sync_error_ms"] == 8.0
    assert dataset_report["pass_rate"] == 0.0


def test_capture_loop_does_not_retimestamp_repeated_wgc_buffers():
    class RepeatingTimestampCapture:
        def __init__(self):
            self.calls = 0
            self.stop_event = None
            self.timeouts = []
            self.rgb = np.zeros((16, 16, 3), dtype=np.uint8)

        def open(self):
            return self

        def get_geometry(self):
            return DisplayGeometry(0, 0, 16, 16, 1.0, True)

        def grab_with_timestamp(self, timeout_s=0.0):
            self.timeouts.append(timeout_s)
            self.calls += 1
            if self.calls == 6:
                self.stop_event.set()
            seq = 1 if self.calls <= 3 else 2
            return self.rgb, self.calls * 1_000_000, seq

        def close(self):
            pass

    capture = RepeatingTimestampCapture()
    recorder = ZeroLagWindowsRecorder(
        RecorderConfig(backend="synthetic", target_fps=1000.0, max_sync_target_ms=25.0),
        capture_adapter=capture,
        backend_name="wgc",
        use_os_raw_input=False,
    )
    capture.stop_event = recorder._stop_event
    thread = __import__("threading").Thread(target=recorder._capture_loop)
    thread.start()
    thread.join(timeout=1.0)

    assert not thread.is_alive()
    assert recorder._capture_polls == 6
    assert recorder._frames_captured == 2
    assert recorder._duplicate_frame_polls == 4
    assert all(timeout >= native_recorder.WGC_STATIC_VERIFY_INTERVAL_S for timeout in capture.timeouts)
    latest = recorder.ring_buffer.latest_frame()
    assert latest is not None and latest.seq == 2
    assert latest.present_ns == 4_000_000
    assert latest.last_verified_ns >= latest.present_ns

    # Under the strict <5ms Gate 2 target, static WGC checks stay under 4ms.
    strict_capture = RepeatingTimestampCapture()
    strict_recorder = ZeroLagWindowsRecorder(
        RecorderConfig(backend="synthetic", target_fps=60.0, max_sync_target_ms=5.0),
        capture_adapter=strict_capture,
        backend_name="wgc",
        use_os_raw_input=False,
    )
    strict_capture.stop_event = strict_recorder._stop_event
    strict_thread = __import__("threading").Thread(target=strict_recorder._capture_loop)
    strict_thread.start()
    strict_thread.join(timeout=1.0)
    assert not strict_thread.is_alive()
    assert all(timeout <= 0.004 for timeout in strict_capture.timeouts)


def test_static_screen_last_verified_ns_passes_25ms_gate_with_strict_causality(tmp_path):
    """Static screen holds advance last_verified_ns without duplicate frames, pass <=25ms, and keep >=2ms causality."""
    from avcs.data.lerobot_v3 import save_lerobot_v3_shards

    ring = PreActionFrameRingBuffer(capacity=16)
    t0 = 1_000_000_000
    f0 = ring.push_frame(np.full((64, 64, 3), 50, dtype=np.uint8), present_ns=t0)
    # 3.0s completely static screen; poll confirms unchanged display at +2992ms
    verified = ring.mark_latest_verified(t0 + 2_992_000_000, expected_seq=f0.seq)
    assert verified == t0 + 2_992_000_000
    assert ring.latest_frame().present_ns == t0

    cfg = RecorderConfig(task_instruction="Static screen click", max_sync_target_ms=25.0)
    geo = DisplayGeometry(0, 0, 1000, 500, 1.0, True)
    asm = RawInputActionAssembler(episode_id="ep_static_ok", geometry=geo, ring_buffer=ring, config=cfg)

    # Click occurs at t0 + 3000ms -> staleness is 8ms (<=25ms), while frame_age is 3000ms
    asm.process_event(RawInputEvent(t0 + 3_000_000_000, "left_down", screen_xy=(250, 200)))
    asm.process_event(RawInputEvent(t0 + 3_040_000_000, "left_up", screen_xy=(250, 200)))

    qa = QADoctor.validate_episode(asm.steps, max_p95_sync_error_ms=25.0)
    assert qa["valid"] is True, f"Static verified hold failed 25ms gate: {qa}"
    assert qa["all_p95_sync_ms"] == pytest.approx(8.0, abs=0.05)
    assert qa["frame_age_p95_ms"] == pytest.approx(3000.0, abs=0.05)
    assert qa["sync_within_25ms"] is True

    # Verify Parquet/MP4 roundtrip preserves frame_verified_ns
    shard_dir = tmp_path / "static_shard"
    save_lerobot_v3_shards([asm.steps], shard_dir, video_mp4=False)
    reloaded = load_lerobot_v3_shards(shard_dir)
    qa_reloaded = QADoctor.audit_dataset(reloaded, max_p95_sync_error_ms=25.0)
    assert qa_reloaded["pass_rate"] == 1.0
    assert qa_reloaded["frame_age_p95_ms"] >= 2999.0

    # Strict causality: post-action frame (<2ms margin) fails even if verified_ns looks valid
    from avcs.data.lerobot_v3 import LeRobotV3TrajectoryEpisode

    bad_causal = [
        LeRobotV3TrajectoryEpisode(
            episode_id="ep_leak",
            step_index=0,
            video_frame_index=0,
            frame_present_ns=t0 + 9_000_000,
            frame_verified_ns=t0 + 9_000_000,
            action_event_ns=t0 + 10_000_000,  # only 1ms margin < 2ms
            screen_width=64,
            screen_height=64,
            action_kind=ACTION_LEFT_CLICK,
        )
    ]
    qa_bad = QADoctor.validate_episode(bad_causal, max_p95_sync_error_ms=25.0)
    assert qa_bad["valid"] is False
    assert any("margin violation" in m for m in qa_bad["issues"])

    # Real >25ms missed-poll staleness still fails the 25ms gate
    stale_ring = PreActionFrameRingBuffer(capacity=8)
    stale_ring.push_frame(np.full((64, 64, 3), 10, dtype=np.uint8), present_ns=t0)
    stale_asm = RawInputActionAssembler(episode_id="ep_stale_35ms", geometry=geo, ring_buffer=stale_ring, config=cfg)
    stale_asm.process_event(RawInputEvent(t0 + 35_000_000, "left_down", screen_xy=(100, 100)))
    qa_stale = QADoctor.validate_episode(stale_asm.steps, max_p95_sync_error_ms=25.0)
    assert qa_stale["valid"] is False
    assert qa_stale["sync_within_25ms"] is False


def test_wgc_bgra_conversion_matches_rgb_channel_order():
    pytest.importorskip("cv2")
    from avcs.data.native_recorder import _wgc_frame_to_rgb

    rng = np.random.default_rng(19)
    bgra = rng.integers(0, 256, size=(37, 53, 4), dtype=np.uint8)
    expected = bgra[:, :, :3][:, :, 2::-1].copy()
    actual = _wgc_frame_to_rgb(bgra)

    assert np.array_equal(actual, expected)
    assert actual.flags.c_contiguous


def test_pr1_d008_dxgi_static_frame_and_d009_drag_hold_no_idle_wait(tmp_path):
    """D-008: DXGI None static returns preserve freshness; D-009: >1s drag hold suppresses idle_wait."""
    import sys
    from types import SimpleNamespace
    from avcs.data.native_recorder import _DXGICaptureAdapter

    # D-008: DXGI static None returns keep same frame_seq instead of raising RuntimeError
    calls = {"n": 0}
    rgb0 = np.full((32, 32, 3), 77, dtype=np.uint8)

    class _FakeCam:
        width = 32
        height = 32

        def grab(self):
            calls["n"] += 1
            return rgb0 if calls["n"] == 1 else None

    fake_dxcam = SimpleNamespace(create=lambda output_color="RGB": _FakeCam())
    orig_mod = sys.modules.get("dxcam")
    sys.modules["dxcam"] = fake_dxcam
    try:
        adapter = _DXGICaptureAdapter().open()
        f1, t1, s1 = adapter.grab_with_timestamp()
        f2, t2, s2 = adapter.grab_with_timestamp()
        assert s1 == 1 and s2 == 1
        assert t2 == t1
        assert np.array_equal(f1, f2)
    finally:
        if orig_mod is not None:
            sys.modules["dxcam"] = orig_mod
        else:
            sys.modules.pop("dxcam", None)

    # D-009: idle_wait is suppressed while _active_drag is open so onset_ns remains strictly pre-drag
    ring = PreActionFrameRingBuffer(capacity=16)
    t0 = 2_000_000_000
    ring.push_frame(np.full((64, 64, 3), 30, dtype=np.uint8), present_ns=t0)
    geo = DisplayGeometry(0, 0, 1920, 1080, 1.0, False)
    cfg = RecorderConfig(idle_wait_interval_ns=200_000_000, min_drag_px=8.0)
    asm = RawInputActionAssembler(episode_id="ep_drag_hold", geometry=geo, ring_buffer=ring, config=cfg)

    asm.process_event(RawInputEvent(t0 + 10_000_000, "left_down", screen_xy=(100, 100)))
    assert asm._active_drag is not None
    # Simulate record_session idle check while drag button is held down >1s:
    if asm._active_drag is None:
        asm.emit_idle_wait(t0 + 1_200_000_000)
    assert asm._last_action_event_ns == 0

    ring.push_frame(np.full((64, 64, 3), 90, dtype=np.uint8), present_ns=t0 + 1_300_000_000)
    drag_step = asm.process_event(RawInputEvent(t0 + 1_400_000_000, "left_up", screen_xy=(350, 350)))
    assert drag_step is not None
    assert drag_step.frame_present_ns == t0
    assert drag_step.action_event_ns == t0 + 10_000_000


def test_pr1_d011_segment_episodes_unique_mp4_and_default_qa_budget(tmp_path):
    """D-011: split segments get distinct episode_ids & non-overwriting MP4s; QADoctor enforces 25ms by default."""
    pytest.importorskip("cv2")
    import io
    from PIL import Image
    from avcs.data.lerobot_v3 import LeRobotV3TrajectoryEpisode, QADoctor, TrajectoryCleaner, load_lerobot_v3_shards, save_lerobot_v3_shards

    buf_a = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 200, 10)).save(buf_a, format="PNG")
    buf_b = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 10, 10)).save(buf_b, format="PNG")

    t0 = 5_000_000_000
    steps = [
        LeRobotV3TrajectoryEpisode(
            episode_id="ep_multi",
            step_index=0,
            video_frame_index=0,
            frame_present_ns=t0,
            action_event_ns=t0 + 4_000_000,
            screen_width=64,
            screen_height=64,
            action_kind=0,
            target_xy=(0.2, 0.2),
            image_bytes=buf_a.getvalue(),
        ),
        LeRobotV3TrajectoryEpisode(
            episode_id="ep_multi",
            step_index=1,
            video_frame_index=1,
            frame_present_ns=t0 + 7_000_000_000,  # >5s gap triggers split
            action_event_ns=t0 + 7_004_000_000,
            screen_width=64,
            screen_height=64,
            action_kind=0,
            target_xy=(0.8, 0.8),
            image_bytes=buf_b.getvalue(),
        ),
    ]
    segs = TrajectoryCleaner.segment_episodes(steps)
    assert len(segs) == 2
    assert segs[0][0].episode_id != segs[1][0].episode_id

    info = save_lerobot_v3_shards(segs, tmp_path / "split_shards", video_mp4=True)
    assert info["episode_count"] == 2
    assert len(info["videos"]) == 2
    assert len(set(info["videos"])) == 2

    reloaded = load_lerobot_v3_shards(tmp_path / "split_shards")
    assert len(reloaded) == 2

    # QADoctor default enforces 25ms without needing explicit max_p95_sync_error_ms
    stale_ep = [
        LeRobotV3TrajectoryEpisode(
            episode_id="ep_stale_def",
            step_index=0,
            video_frame_index=0,
            frame_present_ns=t0,
            action_event_ns=t0 + 40_000_000,
            screen_width=64,
            screen_height=64,
            action_kind=0,
            target_xy=(0.5, 0.5),
        )
    ]
    qa_default = QADoctor.validate_episode(stale_ep)
    assert qa_default["valid"] is False
    assert any("25.00ms budget" in issue for issue in qa_default["issues"])


def test_wgc_adapter_defers_rgb_conversion_and_restores_cv2_threads(monkeypatch):
    import sys
    from types import SimpleNamespace
    import avcs.data.native_recorder as native_recorder

    cv2 = pytest.importorskip("cv2")
    orig_threads = int(cv2.getNumThreads())

    class _FakeControl:
        def __init__(self) -> None:
            self.stopped = False

        def stop(self) -> None:
            self.stopped = True

    class _FakeWindowsCapture:
        instance = None

        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.handlers = {}
            self.control = _FakeControl()
            _FakeWindowsCapture.instance = self

        def event(self, fn):
            self.handlers[fn.__name__] = fn
            return fn

        def emit_bgra(self, value: int) -> None:
            frame = SimpleNamespace(frame_buffer=np.full((8, 12, 4), value, dtype=np.uint8))
            self.handlers["on_frame_arrived"](frame, self.control)

        def start(self) -> None:
            self.emit_bgra(10)

    monkeypatch.setitem(
        sys.modules,
        "windows_capture",
        SimpleNamespace(
            CaptureControl=_FakeControl,
            Frame=object,
            InternalCaptureControl=_FakeControl,
            WindowsCapture=_FakeWindowsCapture,
        ),
    )

    convert_calls = {"n": 0}
    orig_convert = native_recorder._wgc_frame_to_rgb

    def _counting_convert(buf):
        convert_calls["n"] += 1
        return orig_convert(buf)

    monkeypatch.setattr(native_recorder, "_wgc_frame_to_rgb", _counting_convert)

    adapter = native_recorder._WGCCaptureAdapter().open()
    try:
        cap = _FakeWindowsCapture.instance
        assert cap is not None
        assert int(cv2.getNumThreads()) <= 1

        # Multiple unconsumed callbacks do not run BGRA->RGB conversion eagerly.
        cap.emit_bgra(20)
        cap.emit_bgra(30)
        assert convert_calls["n"] == 0

        rgb1, _, seq1 = adapter.grab_with_timestamp(timeout_s=0.0)
        assert seq1 == 3
        assert rgb1.shape == (8, 12, 3)
        assert int(rgb1[0, 0, 0]) == 30
        assert convert_calls["n"] == 1

        # Repeating a read on the same sequence reuses the cached RGB array.
        rgb2, _, seq2 = adapter.grab_with_timestamp(timeout_s=0.0)
        assert seq2 == seq1
        assert np.array_equal(rgb2, rgb1)
        assert convert_calls["n"] == 1

        # grab_raw_with_timestamp returns None on unchanged sequence and skips RGB conversion.
        raw_none, _, raw_seq_none, _ = adapter.grab_raw_with_timestamp(timeout_s=0.0, last_seq=seq1)
        assert raw_none is None
        assert raw_seq_none == seq1
        assert convert_calls["n"] == 1

        cap.emit_bgra(40)
        raw_bgra, _, raw_seq, pix_fmt = adapter.grab_raw_with_timestamp(timeout_s=0.0, last_seq=seq1)
        assert pix_fmt == "bgra"
        assert raw_seq == 4
        assert raw_bgra is not None and raw_bgra.shape == (8, 12, 4)
        assert convert_calls["n"] == 1

        # Ring buffer holds raw_bgra without converting until ensure_jpeg_bytes() materializes a bound step.
        ring = PreActionFrameRingBuffer(capacity=4)
        first_buf = raw_bgra.copy()
        entry = ring.push_frame(first_buf, present_ns=1_000_000, copy_rgb=False, pixel_format=pix_fmt)
        for idx in range(2, 5):
            ring.push_frame(raw_bgra.copy(), present_ns=idx * 1_000_000, copy_rgb=False, pixel_format=pix_fmt)
        recycled = ring.acquire_buffer(raw_bgra.shape, raw_bgra.dtype)
        assert recycled is first_buf  # Unbound oldest slot reused without new allocation

        ring.push_frame(recycled, present_ns=5_000_000, copy_rgb=False, pixel_format=pix_fmt)
        bound_entry = ring.bind_pre_action_frame(6_000_000, min_margin_ns=0)
        assert bound_entry is not None and bound_entry.bound is True
        assert entry.raw_rgb is None and entry.raw_bgra is None
        assert bound_entry.raw_rgb is None and bound_entry.raw_bgra is not None
        assert bound_entry.preview_32x32.shape == (32, 32, 3)
        assert convert_calls["n"] == 1
        jpeg_bytes = bound_entry.ensure_jpeg_bytes()
        assert len(jpeg_bytes) > 0
        assert convert_calls["n"] == 2
        assert bound_entry.raw_bgra is None
    finally:
        adapter.close()

    assert int(cv2.getNumThreads()) == orig_threads


