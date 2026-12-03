"""Tests for Pure-RGB OSWorld HTTP & DesktopEnv VM adapters and fail-closed modality checks."""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading
from typing import Any, Dict, List

from PIL import Image
import pytest

from avcs.eval.osworld_runner import (
    OSWorldObservationContract,
    OSWorldTask,
    PureRGBDesktopEnvAdapter,
    PureRGBOSWorldHTTPAdapter,
    action_to_osworld_command,
    run_osworld_eval,
)
from avcs.eval.phase1_gate import run_phase1_gate
from avcs.models import LocalVAMClient
from avcs.protocol.actions import Action, ActionKind
from avcs.runtime.agent import AceAgent


def _png_bytes(width: int = 320, height: int = 200, color: tuple[int, int, int] = (20, 40, 80)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_action_to_osworld_command_all_primitives() -> None:
    actions = [
        Action(kind=ActionKind.LEFT_CLICK, coordinate=(2000, -5)),
        Action(kind=ActionKind.RIGHT_CLICK, coordinate=(50, 60)),
        Action(kind=ActionKind.DOUBLE_CLICK, coordinate=(120, 240)),
        Action(kind=ActionKind.MOUSE_MOVE, coordinate=(300, 400)),
        Action(kind=ActionKind.LEFT_CLICK_DRAG, start_coordinate=(10, 20), end_coordinate=(110, 120), duration=0.25),
        Action(kind=ActionKind.SCROLL, coordinate=(400, 300), scroll_delta=(0, -240)),
        Action(kind=ActionKind.KEY, keys=["ctrl", "s"]),
        Action(kind=ActionKind.TYPE_TEXT, text="hello'; os.system('bad')", press_enter=True),
        Action(kind=ActionKind.WAIT, duration=0.5),
        Action(kind=ActionKind.STOP, reason="done"),
    ]
    cmds = [action_to_osworld_command(a, screen_width=1280, screen_height=800) for a in actions]
    assert cmds[0]["coordinate"] == [1279, 0]
    assert "button='left'" in cmds[0]["command"]
    assert "button='right'" in cmds[1]["command"]
    assert "doubleClick" in cmds[2]["command"]
    assert "moveTo(x=300, y=400)" in cmds[3]["command"]
    assert "dragTo(110, 120" in cmds[4]["command"]
    assert "scroll(-240" in cmds[5]["command"]
    assert "hotkey('ctrl', 's')" in cmds[6]["command"]
    assert "pyautogui.write(" in cmds[7]["command"] and "press('enter')" in cmds[7]["command"]
    assert cmds[8]["command"] == "WAIT"
    assert cmds[9]["command"] == "DONE"


class _MockOSWorldVMState:
    def __init__(self, leak_a11y: bool = False) -> None:
        self.leak_a11y = leak_a11y
        self.requests: List[Dict[str, Any]] = []
        self.screen_b64 = base64.b64encode(_png_bytes(640, 400)).decode("ascii")
        self.completed = False


def _start_ephemeral_osworld_server(state: _MockOSWorldVMState) -> tuple[ThreadingHTTPServer, str]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            body = json.loads(raw)
            state.requests.append({"route": self.path, "body": body})
            if self.path == "/reset":
                state.completed = False
                resp: Dict[str, Any] = {"screenshot_b64": state.screen_b64}
            elif self.path == "/step":
                state.completed = True
                resp = {"screenshot_b64": state.screen_b64, "done": True, "info": {"ok": True}}
            elif self.path == "/evaluate":
                resp = {"reward": 1.0 if state.completed else 0.0}
            else:
                self.send_response(404)
                self.end_headers()
                return
            if state.leak_a11y:
                resp["a11y_tree"] = {"role": "window", "name": "forbidden"}
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    host, port = srv.server_address
    return srv, f"http://{host}:{port}"


def test_http_osworld_adapter_enforces_pure_rgb_and_runs_rollout(tmp_path: Path) -> None:
    state = _MockOSWorldVMState(leak_a11y=False)
    srv, url = _start_ephemeral_osworld_server(state)
    try:
        adapter = PureRGBOSWorldHTTPAdapter(server_url=url)
        client = LocalVAMClient(endpoint="http://127.0.0.1:0/v1", model="test-mock", allow_offline_mock=True)
        agent = AceAgent(client=client)  # type: ignore[arg-type]
        tasks = [
            OSWorldTask(task_id="vm_task_1", app_domain="chrome", instruction="Click Save", max_steps=3),
            OSWorldTask(task_id="vm_task_2", app_domain="vscode", instruction="Click Run", max_steps=3),
        ]
        res = run_osworld_eval(
            agent=agent,
            tasks=tasks,
            env=adapter,
            contract=OSWorldObservationContract(),
            rollout_log_path=str(tmp_path / "vm_rollouts.jsonl"),
        )
        assert res["task_count"] == 2
        assert res["successes"] == 2
        assert res["deterministic_reset_rate"] == 100.0
        assert res["error_count"] == 0
        assert any(
            req["route"] == "/reset" and req["body"]["env_flags"]["require_a11y_tree"] is False
            for req in state.requests
        )

        # Fail-closed when server leaks forbidden accessibility tree data
        state.leak_a11y = True
        with pytest.raises(ValueError, match="pure-RGB contract violation"):
            adapter.reset(tasks[0])

        # Phase 1 gate smoke wiring records evaluation_mode == live_osworld_vm
        state.leak_a11y = False
        lb_path = tmp_path / "gate1_lb.json"
        lb = run_phase1_gate(
            output_path=str(lb_path),
            showdown_limit=2,
            screenspot_limit=2,
            osworld_tasks_limit=2,
            smoke=True,
            osworld_server_url=url,
        )
        osw = lb["measured_local"]["osworld_verified_smoke"]
        assert osw["evaluation_mode"] == "live_osworld_vm"
        assert osw["osworld_server_url"] == url
        assert osw["successes"] == 2
    finally:
        srv.shutdown()
        srv.server_close()


def test_desktop_env_adapter_contract_and_fail_closed() -> None:
    class _BadEnv:
        observation_type = "a11y_tree"
        require_a11y_tree = True

    with pytest.raises(ValueError, match="observation_type"):
        PureRGBDesktopEnvAdapter(_BadEnv())

    class _GoodEnv:
        observation_type = "screenshot"
        require_a11y_tree = False

        def __init__(self, leak_dom: bool = False) -> None:
            self.leak_dom = leak_dom
            self._img = _png_bytes(800, 600)

        def reset(self, task_config: Dict[str, Any]) -> Dict[str, Any]:
            assert task_config["env_flags"]["use_dom"] is False
            obs: Dict[str, Any] = {"screenshot": self._img}
            if self.leak_dom:
                obs["dom"] = "<html>secret</html>"
            return obs

        def step(self, action: str, pause: float) -> tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
            assert isinstance(action, str) and pause >= 0.0
            return {"screenshot": self._img}, 1.0, True, {"step_ok": True}

        def evaluate(self) -> float:
            return 1.0

    adapter = PureRGBDesktopEnvAdapter(_GoodEnv())
    task = OSWorldTask(task_id="local_1", app_domain="gimp", instruction="Select tool")
    obs = adapter.reset(task)
    assert (obs.width, obs.height) == (800, 600)
    next_obs, done, info = adapter.step(Action(kind=ActionKind.LEFT_CLICK, coordinate=(100, 120)))
    assert (next_obs.width, next_obs.height) == (800, 600)
    assert done is True and info["step_ok"] is True
    assert adapter.evaluate() == 1.0

    bad_obs_adapter = PureRGBDesktopEnvAdapter(_GoodEnv(leak_dom=True))
    with pytest.raises(ValueError, match="pure-RGB contract violation"):
        bad_obs_adapter.reset(task)
