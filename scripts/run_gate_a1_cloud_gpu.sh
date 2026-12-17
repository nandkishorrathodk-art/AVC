#!/usr/bin/env bash
set -euo pipefail

# One-shot Option A Gate A1 bootstrap for Linux GPU VMs (AIC Cloud / Vast.ai RTX 4090 / L4)
# Usage:
#   bash scripts/run_gate_a1_cloud_gpu.sh            # full 557-sample Gate A1 sweep
#   bash scripts/run_gate_a1_cloud_gpu.sh 50         # fast 50-sample smoke check first

EVAL_LIMIT="${1:--1}"
OUT_PATH="${2:-runs/cloud_gpu_gate_a1.json}"

echo "[1/5] GPU & Python environment check..."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python3 --version

echo "[2/5] Installing Option A VLA + WebSocket server dependencies..."
python3 -m pip install -U pip
python3 -m pip install -e ".[vla,server]"
python3 -m pip install websocket-client huggingface_hub PyTurboJPEG httpx
python3 -c "from fastapi.testclient import TestClient; from avcs.runtime import vla_server; TestClient(vla_server.app)" >/dev/null 2>&1 || python3 -m pip install httpx2 || true

echo "[3/5] Checking/installing FlashAttention-2..."
if ! python3 -c "import flash_attn" >/dev/null 2>&1; then
  python3 -m pip install flash-attn --no-build-isolation || echo "[WARN] flash-attn wheel build failed; falling back to SDPA"
fi

echo "[4/5] Staging microsoft/GUI-Actor dependency..."
if [ ! -d /opt/GUI-Actor ]; then
  git clone --depth 1 https://github.com/microsoft/GUI-Actor.git /opt/GUI-Actor
fi
python3 -m pip install -e /opt/GUI-Actor --no-deps

echo "[5/5] Running Gate A1 sweep (eval_limit=${EVAL_LIMIT})..."
python3 -m benchmarks.benchmark_cloud_gpu_option_a \
  --preset l4-gate-a1 \
  --eval-limit "${EVAL_LIMIT}" \
  --download-hf-model \
  --output "${OUT_PATH}" "${@:3}"

echo "DONE! Report saved to: ${OUT_PATH}"
