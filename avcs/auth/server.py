"""Parth Labs AVC Platform & Unified Gateway Server.

Provides:
1. Authentication & Entitlement Verification: POST /v1/auth/verify
2. OpenAI-Compatible Cognitive Reasoning Gateway: POST /v1/chat/completions
3. Model Discovery & Health Telemetry: GET /v1/models, GET /health
4. Standalone zero-dependency runtime + Cloudflare Tunnel / Railway / Render ready.
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional

from avcs.auth.license import (
    LicenseConfigurationError,
    LicenseError,
    LicenseManager,
    LicensePayload,
    LicenseTier,
    get_machine_fingerprint,
)

SERVER_VERSION = "1.0.0"
GATEWAY_NAME = "Parth Labs AVC Unified Gateway"


class EnterpriseLicensingServer:
    """Enterprise licensing engine for issuance and node validation."""

    def __init__(self, master_signing_key: Optional[str] = None) -> None:
        self.manager = LicenseManager(signing_key=master_signing_key)

    def issue_enterprise_license(
        self,
        org_id: str,
        tier: LicenseTier = LicenseTier.ENTERPRISE,
        duration_days: int = 365,
        max_seats: int = 50,
        bind_to_machine: Optional[str] = None,
        custom_features: Optional[list[str]] = None,
    ) -> str:
        """Issues an air-gapped cryptographic license key."""
        features = custom_features or [
            "realtime_60fps",
            "foveal_acuity_engine",
            "domless_uiml_tree",
            "visual_diff_engine",
            "neuromuscular_servoing",
            "shared_memory_ipc",
            "commercial_redistribution",
        ]
        return self.manager.generate_license_key(
            org_id=org_id,
            tier=tier,
            duration_days=duration_days,
            max_seats=max_seats,
            machine_fingerprint=bind_to_machine,
            features=features,
        )

    def verify_node(
        self,
        license_token: str,
        expected_machine_fingerprint: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validates node entitlement and machine binding."""
        fp = expected_machine_fingerprint or get_machine_fingerprint()
        payload = self.manager.verify_license(license_token, expected_machine_fingerprint=fp)
        return {
            "valid": True,
            "license_id": payload.license_id,
            "org_id": payload.org_id,
            "tier": payload.tier,
            "max_seats": payload.max_seats,
            "expires_in_days": round((payload.expires_at - time.time()) / 86400.0, 1),
            "features": payload.features,
        }

    def verify_api_key(self, api_key: str) -> Dict[str, Any]:
        """Cryptographically verifies an API key via HMAC-SHA256."""
        return self.manager.verify_api_key(api_key)


def _allowed_cors_origin(origin_header: Optional[str]) -> Optional[str]:
    """Allow explicit configured origins or loopback origins only (never wildcard `*`)."""
    origin = (origin_header or "").strip()
    if not origin:
        return None
    extra = {
        o.strip().rstrip("/")
        for o in os.environ.get("AVCS_CORS_ALLOWED_ORIGINS", "").split(",")
        if o.strip()
    }
    normalized = origin.rstrip("/")
    if normalized in extra:
        return origin
    parsed = urllib.parse.urlparse(origin)
    if parsed.scheme in ("http", "https") and (parsed.hostname or "").lower() in (
        "127.0.0.1",
        "localhost",
        "::1",
    ):
        return origin
    return None


def _authenticate_gateway_token(token: str) -> tuple[int, Dict[str, Any]]:
    """Verify an API key fail-closed using configured AVCS_SIGNING_KEY HMAC verification."""
    try:
        verifier = EnterpriseLicensingServer()
    except LicenseConfigurationError:
        return 503, {"error": "Gateway authentication signing key (AVCS_SIGNING_KEY) is not configured"}

    try:
        claims = verifier.verify_api_key(token)
        return 200, claims
    except LicenseError as exc:
        return 403, {"error": f"Invalid or tampered AVC_API_KEY: {exc}"}


class ParthLabsGatewayHandler(http.server.BaseHTTPRequestHandler):
    """HTTP Request Handler implementing the Parth Labs Unified API Gateway."""

    def _send_cors_headers(self) -> None:
        allowed_origin = _allowed_cors_origin(self.headers.get("Origin"))
        if allowed_origin:
            self.send_header("Access-Control-Allow-Origin", allowed_origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send_json(self, status_code: int, data: Dict[str, Any]) -> None:
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?")[0].rstrip("/")
        if path in ("", "/health"):
            self._send_json(200, {
                "service": GATEWAY_NAME,
                "version": SERVER_VERSION,
                "status": "healthy",
                "uptime": time.time(),
            })
        elif path in ("/v1/models", "/models"):
            self._send_json(200, {
                "object": "list",
                "data": [
                    {"id": "avc-reasoner-v1", "object": "model", "owned_by": "parth-labs"},
                    {"id": "avc-cortex-v1", "object": "model", "owned_by": "parth-labs"},
                ]
            })
        else:
            self._send_json(404, {"error": f"Endpoint not found: {path}"})

    def do_POST(self) -> None:
        path = self.path.split("?")[0].rstrip("/")
        content_length = int(self.headers.get("Content-Length", 0))
        raw_body = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else "{}"
        try:
            body = json.loads(raw_body)
        except Exception:
            body = {}

        # 1. License & Vault Verification Endpoint
        if path in ("/v1/auth/verify", "/auth/verify"):
            api_key = (
                body.get("api_key") or self.headers.get("Authorization", "").replace("Bearer ", "")
            ).strip()
            if not api_key:
                self._send_json(401, {"error": "Missing API key"})
                return

            auth_code, claims = _authenticate_gateway_token(api_key)
            if auth_code != 200:
                self._send_json(auth_code, claims)
                return

            self._send_json(200, {
                "valid": True,
                "status": "authorized",
                "org_id": claims.get("org_id", "unknown"),
                "tier": claims.get("tier", "developer"),
                "quota_remaining": 10000,
                "server_time": time.time(),
            })

        # 2. OpenAI-Compatible Chat Completions Routing Endpoint
        elif path in ("/v1/chat/completions", "/chat/completions"):
            auth_header = self.headers.get("Authorization", "")
            token = auth_header.replace("Bearer ", "").strip()
            if not token:
                self._send_json(401, {"error": "Authentication Required: Missing Bearer AVC_API_KEY"})
                return

            auth_code, auth_err = _authenticate_gateway_token(token)
            if auth_code != 200:
                self._send_json(auth_code, auth_err)
                return

            # Cloud backend proxy forwarding is disabled in 100% self-contained local VLA mode.
            # Route strictly locally (loopback-only if configured) without outbound cloud API calls.
            target_url = os.environ.get("AVCS_LOCAL_VAM_ENDPOINT", "").strip()
            parsed_target = urllib.parse.urlparse(target_url) if target_url else None
            if (
                parsed_target is not None
                and parsed_target.scheme in ("http", "https")
                and (parsed_target.hostname or "").lower() in ("127.0.0.1", "localhost", "::1")
            ):
                try:
                    body_copy = dict(body)
                    body_copy["model"] = os.environ.get("AVCS_LOCAL_VAM_MODEL", "Qwen2.5-VL-3B-Instruct")
                    req = urllib.request.Request(
                        target_url,
                        data=json.dumps(body_copy).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=30.0) as resp:
                        resp_data = json.loads(resp.read().decode("utf-8"))
                    self._send_json(200, resp_data)
                    return
                except Exception:
                    pass

            # Local fail-closed fallback (WAIT)
            messages = body.get("messages", [])
            last_prompt = messages[-1].get("content", "") if messages else ""

            response_content = json.dumps({
                "action": "wait",
                "target": "None",
                "reason": "Local-only VLA gateway fallback (cloud proxy disabled).",
            })

            completion = {
                "id": "chatcmpl-parth-avc-gateway",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "avc-reasoner-v1",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": response_content,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 128, "completion_tokens": 32, "total_tokens": 160},
            }
            self._send_json(200, completion)

        else:
            self._send_json(404, {"error": f"Endpoint not found: {path}"})


def run_gateway_server(port: Optional[int] = None, host: str = "127.0.0.1") -> None:
    """Launch the live HTTP API Gateway server."""
    if port is None:
        port = int(os.environ.get("PORT", 8000))
    server_address = (host, port)
    httpd = http.server.ThreadingHTTPServer(server_address, ParthLabsGatewayHandler)
    httpd.daemon_threads = True
    print("=" * 65)
    print(f" {GATEWAY_NAME} v{SERVER_VERSION}")
    print(f" Server active at http://{host}:{port}/v1")
    print(" Ready for Cloudflare Tunnel / Railway / Render deployment.")
    print("=" * 65)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Gateway] Shutting down cleanly.")
        httpd.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Parth Labs AVC Platform Gateway")
    parser.add_argument("--serve", action="store_true", help="Launch the HTTP API Gateway server")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)), help="Port to bind server (default: 8000)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--issue", action="store_true", help="Issue an enterprise license key")
    parser.add_argument("--verify", type=str, help="Verify a license token")
    parser.add_argument("--org", type=str, default="enterprise_client", help="Organization ID")
    parser.add_argument("--tier", type=str, default="enterprise", choices=["trial", "developer", "pro", "enterprise"])
    parser.add_argument("--days", type=int, default=365, help="Validity duration in days")
    parser.add_argument("--seats", type=int, default=10, help="Maximum seats")
    args = parser.parse_args()

    if args.serve:
        run_gateway_server(port=args.port, host=args.host)
    elif args.issue:
        server = EnterpriseLicensingServer()
        token = server.issue_enterprise_license(
            org_id=args.org,
            tier=LicenseTier(args.tier),
            duration_days=args.days,
            max_seats=args.seats,
        )
        print("Generated License Token:")
        print(token)
    elif args.verify:
        server = EnterpriseLicensingServer()
        res = server.verify_node(args.verify)
        print(json.dumps(res, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
