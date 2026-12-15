"""Gate A2 regression tests: auth HMAC/CORS, SHA-256 weight downloads, MCP kernel gate, COM TTS, lazy data import."""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from avcs.auth.license import LicenseManager, LicenseTier
from avcs.auth.server import EnterpriseLicensingServer, ParthLabsGatewayHandler, main as auth_main
from avcs.control.capability import CapabilityKernel
from avcs.mcp.server import AVCSMCPServer
from avcs.voice.tts import VoiceProfile, WindowsNaturalSpeechEngine


def _start_test_gateway() -> tuple[object, int]:
    import http.server

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ParthLabsGatewayHandler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def test_auth_gateway_rejects_stub_keys_and_enforces_hmac(monkeypatch: pytest.MonkeyPatch) -> None:
    signing_key = "test-signing-key-at-least-32-bytes-long!"
    monkeypatch.setenv("AVCS_SIGNING_KEY", signing_key)

    srv = EnterpriseLicensingServer()
    assert not hasattr(srv, "master_key")

    valid_api_key = LicenseManager(signing_key=signing_key).generate_api_key(
        org_id="org_enterprise", tier=LicenseTier.ENTERPRISE
    )

    httpd, port = _start_test_gateway()
    try:
        for fake_key in (
            "avc_live_arbitrary_fake_key",
            "avc_test_arbitrary_fake_key",
            "avcs-community-free-2026",
            "avc-community-free-2026",
        ):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(
                "POST",
                "/v1/auth/verify",
                body=json.dumps({"api_key": fake_key}),
                headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            )
            resp = conn.getresponse()
            assert resp.status == 403, f"Fake key {fake_key} unexpectedly allowed"
            assert resp.getheader("Access-Control-Allow-Origin") is None
            conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/v1/auth/verify",
            body=json.dumps({"api_key": valid_api_key}),
            headers={"Content-Type": "application/json", "Origin": "http://localhost:3000"},
        )
        resp = conn.getresponse()
        payload = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 200
        assert payload["valid"] is True
        assert payload["org_id"] == "org_enterprise"
        assert resp.getheader("Access-Control-Allow-Origin") == "http://localhost:3000"
        conn.close()

        monkeypatch.delenv("AVCS_SIGNING_KEY", raising=False)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"messages": [{"role": "user", "content": "hi"}]}),
            headers={"Authorization": f"Bearer {valid_api_key}", "Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        assert resp.status == 503
        conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_auth_gateway_cli_defaults_to_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    def _fake_run_gateway_server(port=None, host="127.0.0.1"):
        captured["host"] = host
        captured["port"] = port

    import avcs.auth.server as auth_server

    monkeypatch.setattr(auth_server, "run_gateway_server", _fake_run_gateway_server)
    monkeypatch.setattr(sys, "argv", ["avcs-auth", "--serve"])
    auth_main()
    assert captured["host"] == "127.0.0.1"


def test_weights_download_requires_verified_sha256_and_weights_only(tmp_path: Path) -> None:
    from avcs.weights import _safe_torch_load, download_weights

    src_file = tmp_path / "dummy_weights.pt"
    import torch

    torch.save({"layer.weight": torch.ones(2, 2)}, src_file)
    digest = hashlib.sha256(src_file.read_bytes()).hexdigest()
    file_url = src_file.resolve().as_uri()

    with pytest.raises(ValueError, match="expected_sha256"):
        download_weights(dest_path=str(tmp_path / "out1.pt"), url=file_url, verbose=False)

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        download_weights(
            dest_path=str(tmp_path / "out2.pt"),
            url=file_url,
            verbose=False,
            expected_sha256="0" * 64,
        )
    assert not (tmp_path / "out2.pt").exists()

    dest = download_weights(
        dest_path=str(tmp_path / "out3.pt"),
        url=file_url,
        verbose=False,
        expected_sha256=digest,
    )
    loaded = _safe_torch_load(dest, device="cpu")
    assert torch.equal(loaded["layer.weight"], torch.ones(2, 2))


def test_mcp_physical_motor_enforces_capability_kernel() -> None:
    eye = MagicMock()
    srv = AVCSMCPServer(eye=eye, force_virtual_motor=False)

    for tool_name, arguments in (
        ("click", {"x": 0.5, "y": 0.5, "confidence": 0.99}),
        ("click", {"query": "Save"}),
        ("type_text", {"text": "hello"}),
        ("type_into", {"query": "Search", "text": "hello"}),
        ("press_hotkey", {"keys": ["ctrl", "s"]}),
    ):
        resp = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            }
        )
        assert resp is not None
        assert resp["result"]["isError"] is True
        assert "CapabilityKernel" in resp["result"]["content"][0]["text"]

    assert eye.click_target.call_count == 0
    assert eye.steer_hand_physical.call_count == 0
    assert eye.type_text.call_count == 0
    assert eye.press_hotkey.call_count == 0

    srv_granted = AVCSMCPServer(
        eye=eye,
        force_virtual_motor=False,
        capability_kernel=CapabilityKernel(granted_ops=["press_hotkey"]),
    )
    resp_blocked_shortcut = srv_granted.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "press_hotkey", "arguments": {"keys": ["win", "r"]}},
        }
    )
    assert resp_blocked_shortcut["result"]["isError"] is True
    assert "blocked privileged OS shortcut" in resp_blocked_shortcut["result"]["content"][0]["text"]


def test_windows_natural_speech_engine_com_lifecycle_repeat_safe() -> None:
    for _ in range(3):
        eng = WindowsNaturalSpeechEngine()
        if eng.available():
            clip = eng.synthesize("", VoiceProfile())
            assert clip.is_empty


def test_avcs_data_import_does_not_eagerly_import_torch() -> None:
    code = (
        "import sys; "
        "import avcs.data; "
        "from avcs.data.provenance import DataProvenanceGate; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
