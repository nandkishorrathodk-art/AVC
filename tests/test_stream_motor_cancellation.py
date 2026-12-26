"""Mocked input traces only; no real Windows input is emitted."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from avcs_sdk import hand_motor as hm


@pytest.fixture
def motor(monkeypatch):
    monkeypatch.setattr(hm, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(hm.time, "sleep", lambda _: None)
    monkeypatch.setattr(hm.CornerBreakoutFailSafe, "get_screen_dimensions", lambda: (1000, 1000))
    monkeypatch.setattr(hm, "_VkKeyScanW", lambda code: code)
    monkeypatch.setattr(hm, "_keybd_event", Mock())
    monkeypatch.setattr(hm, "_mouse_event", Mock())
    result = object.__new__(hm.HandMotor)
    result._latched = False
    result.failsafe = SimpleNamespace(is_latched=False, poll_hardware=lambda: False,
                                     get_hardware_cursor_pos=lambda: (100, 100),
                                     check_coordinates=lambda *args: None)
    result.stream_guard = lambda: False
    return result


@pytest.mark.parametrize("method,args", [("key", ("enter",)), ("hotkey", ("ctrl", "s")),
                                          ("type_text", ("abc",))])
def test_revoked_keyboard_proposal_emits_no_input(motor, method, args):
    with pytest.raises(RuntimeError, match="Stream"):
        getattr(motor, method)(*args)
    hm._keybd_event.assert_not_called()


def test_chord_cancellation_releases_modifier(motor):
    motor.stream_guard = lambda: not hm._keybd_event.called
    with pytest.raises(RuntimeError, match="Stream"):
        motor.hotkey("ctrl", "s")
    assert hm._keybd_event.call_args_list == [((0x11, 0, 0, 0),), ((0x11, 0, 2, 0),)]


def test_typing_cancellation_stops_before_next_character(motor):
    motor.stream_guard = lambda: not hm._keybd_event.called
    with pytest.raises(RuntimeError, match="Stream"):
        motor.type_text("abc")
    assert hm._keybd_event.call_args_list == [((ord("a"), 0, 0, 0),), ((ord("a"), 0, 2, 0),)]


def test_scroll_checks_each_axis(motor):
    motor.stream_guard = lambda: not hm._mouse_event.called
    with pytest.raises(RuntimeError, match="Stream"):
        motor.scroll(1, horizontal_delta=1)
    assert hm._mouse_event.call_count == 1
    assert hm._mouse_event.call_args.args[0] == hm.MOUSEEVENTF_WHEEL


def test_drag_cancellation_releases_button_before_any_waypoint(motor):
    motor.stream_guard = lambda: not hm._mouse_event.called
    motor.move_to = lambda *args: True
    motor.generate_trajectory = lambda *args: [(101, 101)]
    motor.set_cursor_pos = Mock()
    motor.step_duration_ms = 5
    with pytest.raises(RuntimeError, match="Stream"):
        motor.drag(100, 100, 200, 200)
    motor.set_cursor_pos.assert_not_called()
    assert [call.args[0] for call in hm._mouse_event.call_args_list] == [2, 4]
