# `avcs-client-sdk` — Standalone Pure-RGB Thin Client SDK

`sdk/` is a **self-contained, IP-isolated client space** designed to run on developer or edge machines without shipping `avcs/` model architecture, training pipelines, checkpoints, PyTorch, or Transformers.

## Key Properties

- **Zero Core IP / Weight Dependencies:** Imports no `avcs`, `avcs_sdk`, `forge`, `torch`, or `transformers` modules — only `numpy`, `Pillow`, and Python stdlib `urllib`.
- **Pure-RGB Wire Contract:** Captures/accepts raw RGB frames and communicates over `/health` and `POST /act` against an `avcs.runtime.vla_server` process.
- **Fail-Closed Client Policy:** `ClientCapabilityPolicy` enforces explicit `granted_ops`, optional `allowed_queries`, non-degenerate frame structure checks, finite normalized `[0, 1]` coordinates, and `peak_probability >= 0.75` before any local executor callback runs.

## Install Standalone

```bash
python -m pip install -e ./sdk
```

## Example Usage

```python
import numpy as np
from avcs_client import ClientCapabilityPolicy, RemoteVLAClient

client = RemoteVLAClient(
    server_url="http://127.0.0.1:8000",
    policy=ClientCapabilityPolicy(granted_ops=["click"], min_peak_probability=0.75),
)
health = client.health()
prediction = client.predict(frame_rgb, instruction="Click the Save button")
decision = client.authorize_prediction(prediction, frame_rgb=frame_rgb)
if decision.allowed:
    print("Safe to dispatch:", decision.action, decision.normalized_xy)
```
