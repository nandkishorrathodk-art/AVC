# AVCS v1 API & Base URL Specification

> **Status:** Target production gateway contract (not yet wired as a unified `/v1` router).
> Existing active VLA server routes remain in [vla_server.py](../avcs/runtime/vla_server.py) (`/health`, `/act`, `/ws/act`),
> streaming client in [vla_client.py](../avcs/runtime/vla_client.py), local bridge in
> [local_vla_bridge.py](../avcs_sdk/local_vla_bridge.py), and legacy System 1 perception routes in
> [api.py](../avcs/server/api.py) (`/v1/health`, `/v1/perceive`, `/v1/ground`, `/v1/foveate`, `/v1/verify_focus`, `/v1/plan_trajectory`).
> Do not rename existing routes before Phase 1 gates close; keep `/health`, `/act`, and `/ws/act` as deprecated aliases when `/v1` ships.

## Locked Architecture Invariants

- **Pure-RGB Pixel Only:** No DOM, no `a11y_tree`, no external OCR, no Set-of-Marks, and no Win32 window-title scraping in request/response payloads or inference.
- **Single-pass action policy (`decode_tokens=0` normal path):** Serves `GUI-Actor-3B-Qwen2.5-VL` + `ParallelActionHeads` on AVCS-controlled cloud GPUs. No general dialogue, chain-of-thought, or third-party hosted-model API fallback.
- **Client-side Fail-Closed Capability Kernel:** The server **never** grants OS execution permissions. `peak_probability` and `abstain` are advisory; the local Windows `CapabilityKernel` enforces explicit grants, finite `peak_probability >= 0.75`, and local `WAIT`/`STOP` fallback on uncertainty.

---

## 1. Current Repo Audit vs Hosted Frontier APIs (OpenAI / Anthropic)

| Capability | OpenAI / Anthropic | `AVCS-v1` Today |
| --- | --- | --- |
| Versioned `/v1/*` contract | Unified `/v1/*` + OpenAPI | Split: active VLA unversioned (`/act`, `/ws/act`), legacy System 1 uses `/v1/*` |
| Model registry (`GET /v1/models`) | Yes (`gpt-*`, `claude-*`) | Not implemented (`checkpoint_sha256` exposed on `/health` only) |
| Auth, rate limits, usage metering | Multi-tenant keys, quotas, billing | Single static `AVCS_VLA_API_KEY` (HMAC compare); `avcs/auth/` and `avcs/billing/` not wired into `vla_server.py` |
| Structured error envelope | Typed `{error: {type, code, request_id}}` | Standard FastAPI `HTTPException(detail=...)` |
| Explicit session lifecycle | Sessions / TTL / cleanup | Implicit `session_id` string for `RollingKVMemory` only |
| Real-time binary frame stream | Realtime / video stream | **Built:** `WS /ws/act` with raw TurboJPEG + stale-frame coalescing |
| Local fail-closed OS kernel | Client-implemented | **Built-in:** local `CapabilityKernel` (`peak_probability >= 0.75`) |
| General chat / CoT / tool calling | Yes | **Out of scope by design** (action policy only) |
| Native audio streaming | Yes | Deferred to Phase 7 |

---

## 2. Base URLs

| Environment | HTTP Base URL | WebSocket Stream URL |
| --- | --- | --- |
| Local dev | `http://127.0.0.1:8000/v1` | `ws://127.0.0.1:8000/v1/stream` |
| Staging (Cloud GPU) | `https://api-staging.<your-domain>/v1` | `wss://api-staging.<your-domain>/v1/stream` |
| Production (Cloud GPU) | `https://api.<your-domain>/v1` | `wss://api.<your-domain>/v1/stream` |

---

## 3. Authentication

- Header: `Authorization: Bearer avcs_live_<token>` (or `X-API-Key`). Test keys use prefix `avcs_test_`.
- Scopes: `models:read`, `sessions:write`, `act:invoke`, `stream:open`.
- **Production rule:** Do not pass `?api_key=` in WebSocket query strings (leaks into proxy/access logs). Use request headers or exchange the API key for a short-lived single-use WS ticket returned by `POST /v1/sessions`.
- Loopback-only unauthenticated mode remains restricted to `127.0.0.1` / `localhost` / `::1` for local dev.

---

## 4. Endpoints

| Method & Path | Auth | Purpose |
| --- | --- | --- |
| `GET /v1/health` | None | Liveness probe (process alive) |
| `GET /v1/ready` | Optional | Readiness probe (`has_fast_engine`, `checkpoint_loaded`, `checkpoint_sha256`, `device`, `queue_depth`) |
| `GET /v1/models` | `models:read` | List served models, `checkpoint_sha256`, `max_pixels`, `action_vocab`, `capabilities` |
| `POST /v1/sessions` | `sessions:write` | Allocate stateful `RollingKVMemory` session (`ttl_s`, `screen`), returns `session_id` + optional `ws_ticket` |
| `DELETE /v1/sessions/{session_id}` | `sessions:write` | Immediately purge session memory |
| `POST /v1/act` | `act:invoke` | Single-frame Pure-RGB HTTP inference (low-frequency / fallback) |
| `WSS /v1/stream` | `stream:open` | **Primary real-time path:** binary TurboJPEG frames + JSON control/action envelopes (stale-frame coalescing, `max_action_age_ms`) |
| `POST /v1/feedback` | `act:invoke` | Opt-in post-action outcome (`executed`, `blocked_by_kernel`, `post_pixel_diff_ratio`) for telemetry / future RL |

---

## 5. `POST /v1/act` Contract

### Request
```json
{
  "model": "avcs-vla-3b-win11",
  "session_id": "sess_01j...",
  "seq": 42,
  "instruction": "Open Notepad and save the file",
  "screen": { "width": 1920, "height": 1200, "dpi_scale": 1.5 },
  "frame": { "encoding": "jpeg", "data_b64": "..." },
  "capture_ts_ms": 1766596000123,
  "max_action_age_ms": 500,
  "motor_context": { "cursor_xy": [0.42, 0.61], "prev_action": "mouse_move" }
}
```

### Response
```json
{
  "id": "act_01j...",
  "model": "avcs-vla-3b-win11",
  "checkpoint_sha256": "af64ad2d...",
  "session_id": "sess_01j...",
  "seq": 42,
  "action": "left_click",
  "normalized_xy": [0.092, 0.949],
  "coordinate": [177, 1139],
  "start_coordinate": null,
  "end_coordinate": null,
  "scroll_delta": null,
  "keys": null,
  "text_payload": null,
  "peak_probability": 0.89,
  "abstain": false,
  "coord_strategy": "ms_region_center",
  "usage": { "visual_tokens": 936, "prefill_tokens": 1055, "decode_tokens": 0 },
  "latency_ms": { "decode": 4.2, "queue": 0.3, "inference": 813.8, "total": 818.3 }
}
```

*(Note: Measured latency on T4 FP16 SDPA untouched weights with `guards=0, pfx_kv=1` is `813.75 ms` P50 at `752,640 px` and `598.47 ms` at `501,760 px`; `<350 ms` remains unmet on T4. See [VLA_LATENCY_GATE.md](VLA_LATENCY_GATE.md).)*

---

## 6. Unified Error Envelope

```json
{
  "error": {
    "type": "rate_limit_error",
    "code": "rate_limit_exceeded",
    "message": "Session stream limit reached.",
    "request_id": "req_01j...",
    "retryable": true
  }
}
```

| HTTP Status | `code` | Meaning |
| --- | --- | --- |
| `400` | `invalid_frame` / `invalid_request` | Malformed image, dimensions, or schema |
| `401` | `invalid_api_key` | Missing or invalid bearer / `X-API-Key` |
| `403` | `scope_denied` | Valid key lacking required endpoint scope |
| `409` | `stale_frame_dropped` | Frame age exceeded `max_action_age_ms` |
| `429` | `rate_limit_exceeded` | Per-key or per-session rate limit hit |
| `503` | `model_loading` / `gpu_overloaded` | Engine not ready or queue saturated |
