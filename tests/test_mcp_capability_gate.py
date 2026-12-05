"""Regression tests for the MCP capability gate.

A stub eye is used instead of the real ScreenEye because the real capture
backend is platform-specific and would touch a physical display. The gate
itself is pure policy code, so the stub exercises the real code path.
"""
import inspect

from avcs.control.capability import CapabilityKernel
from avcs.mcp.server import AVCSMCPServer, run_mcp_server


class _StubEye:
    source = None

    def __init__(self):
        self.typed = []
        self.clicked = []

    def type_text(self, text, clear_first=False, press_enter=False, force_virtual=True):
        self.typed.append((text, force_virtual))

    def type_into(self, query, text, clear_first=True, press_enter=True, force_virtual=True):
        self.typed.append((text, force_virtual))
        return True

    def click_target(self, query, button="left", force_virtual=True):
        self.clicked.append(query)
        return True

    def steer_hand_physical(self, target_gaze, click_on_arrival=True, force_virtual=True, realtime=False):
        self.clicked.append(tuple(target_gaze))
        return type("Result", (), {"contact_acquired": True})()

    def locate(self, query):
        return 0.5, 0.5

    def close(self):
        pass


def _call(server, name, arguments):
    response = server.handle_request({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })
    return response["result"]


def test_default_kernel_denies_actuation():
    eye = _StubEye()
    server = AVCSMCPServer(eye=eye)
    result = _call(server, "type_text", {"text": "hello"})
    assert result["isError"] is True
    assert eye.typed == []


def test_explicit_grant_allows_actuation():
    eye = _StubEye()
    server = AVCSMCPServer(eye=eye, kernel=CapabilityKernel(granted_ops=["type_text"]))
    result = _call(server, "type_text", {"text": "hello"})
    assert result["isError"] is False
    assert eye.typed == [("hello", True)]


def test_coordinate_click_denied_without_grant():
    eye = _StubEye()
    server = AVCSMCPServer(eye=eye)
    result = _call(server, "click", {"x": 0.5, "y": 0.5})
    assert result["isError"] is True
    assert eye.clicked == []


def test_live_actuation_is_opt_in():
    assert inspect.signature(run_mcp_server).parameters["force_virtual"].default is True
    server = AVCSMCPServer(eye=_StubEye())
    assert server.force_virtual_motor is True
    assert server.kernel.has_any_mutating_grant is False
