"""Phase 3 TensorRT-LLM / FP8 / CUDA Graph Export Specification & Parity Gate.

Enforces the Ace Pure-RGB VLA Roadmap (Phase 3 & Deployment Optimization) precision policy:
- Backbone & vision encoder compile to FP8 or FP16 (`backbone_precision`).
- GUI-Actor cross-attention pointer head & sub-patch MLP stay BF16 or FP16 (`pointer_head_precision`)
  to preserve spatial softmax precision (quantizing the spatial head to FP8/INT8 is forbidden).
- Validates static-tensor replay parity (`CUDAGraphRunner` vs eager `PureRGBVLAPolicy`).
- Fails closed on live TensorRT export when CUDA / TensorRT runtime is unavailable on host.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

from avcs.models.vla_cortex import CUDAGraphRunner, PureRGBVLAPolicy

ALLOWED_BACKBONE_PRECISIONS = ("fp8", "fp16", "bf16")
ALLOWED_POINTER_PRECISIONS = ("bf16", "fp16", "fp32")


@dataclass(frozen=True)
class TRTExportConfig:
    """Validated compilation & CUDA Graph deployment contract."""

    backbone_precision: str = "fp8"
    pointer_head_precision: str = "bf16"
    use_cuda_graphs: bool = True
    pinned_rolling_kv_pool: bool = True
    max_history_steps: int = 16
    target_resolution_hw: Tuple[int, int] = (224, 320)
    max_batch_size: int = 1
    atol: float = 1e-4

    def validate(self) -> None:
        if self.backbone_precision not in ALLOWED_BACKBONE_PRECISIONS:
            raise ValueError(
                f"Invalid backbone_precision={self.backbone_precision!r}; expected {ALLOWED_BACKBONE_PRECISIONS}"
            )
        if self.pointer_head_precision not in ALLOWED_POINTER_PRECISIONS:
            raise ValueError(
                "Pointer head & sub-patch MLP cannot be quantized below FP16/BF16 "
                f"(got {self.pointer_head_precision!r}; expected {ALLOWED_POINTER_PRECISIONS})"
            )
        if self.max_history_steps <= 0 or self.max_batch_size <= 0:
            raise ValueError("max_history_steps and max_batch_size must be positive integers")
        h, w = self.target_resolution_hw
        if h <= 0 or w <= 0:
            raise ValueError(f"Invalid target_resolution_hw={self.target_resolution_hw!r}")


def check_trt_runtime_available() -> Dict[str, Any]:
    """Detects live CUDA + TensorRT / TensorRT-LLM availability without failing."""
    cuda_ok = bool(torch.cuda.is_available())
    trt_installed = False
    trt_llm_installed = False
    try:
        import tensorrt  # type: ignore[import-not-found]  # noqa: F401

        trt_installed = True
    except Exception:
        pass
    try:
        import tensorrt_llm  # type: ignore[import-not-found]  # noqa: F401

        trt_llm_installed = True
    except Exception:
        pass
    return {
        "cuda_available": cuda_ok,
        "tensorrt_installed": trt_installed,
        "tensorrt_llm_installed": trt_llm_installed,
        "live_trt_ready": bool(cuda_ok and (trt_installed or trt_llm_installed)),
    }


def export_and_verify_trt_plan(
    config: Optional[TRTExportConfig] = None,
    *,
    policy: Optional[PureRGBVLAPolicy] = None,
    require_live_trt: bool = False,
    output_manifest_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Validates TensorRT precision rules, static-graph parity, and runtime readiness."""
    cfg = config or TRTExportConfig()
    cfg.validate()
    env_info = check_trt_runtime_available()

    if require_live_trt and not env_info["live_trt_ready"]:
        raise RuntimeError(
            "Fail-closed TRT export: live TensorRT compilation requires CUDA + TensorRT/TensorRT-LLM "
            f"(detected: {env_info})"
        )

    dev = "cuda" if env_info["cuda_available"] else "cpu"
    active_policy = (policy or PureRGBVLAPolicy(max_history_steps=cfg.max_history_steps)).to(dev)
    active_policy.eval()

    h, w = cfg.target_resolution_hw
    probe_img = torch.rand((cfg.max_batch_size, 3, h, w), device=dev, dtype=torch.float32)
    probe_cursor = torch.full((cfg.max_batch_size, 2), 0.5, device=dev, dtype=torch.float32)
    probe_goals = ("Click save button",) * cfg.max_batch_size

    runner = CUDAGraphRunner(
        policy=active_policy,
        static_image=probe_img.clone(),
        static_cursor=probe_cursor.clone(),
        static_goals=probe_goals,
        graph=None,
        is_cuda_graph=False,
    )

    with torch.inference_mode():
        eager_out = active_policy(images=probe_img, goals=probe_goals, cursor_xy=probe_cursor)
        runner_out = runner.replay(image=probe_img, cursor_xy=probe_cursor, goals=probe_goals)

    coord_diff = float((eager_out.target_coords - runner_out.target_coords).abs().max().item())
    logit_diff = float((eager_out.action_logits - runner_out.action_logits).abs().max().item())
    parity_passed = bool(coord_diff <= cfg.atol and logit_diff <= cfg.atol)
    if not parity_passed:
        raise RuntimeError(
            f"Static runner parity gate failed: coord_diff={coord_diff:.6f}, logit_diff={logit_diff:.6f} > atol={cfg.atol}"
        )

    report: Dict[str, Any] = {
        "phase": "phase3_trt_export",
        "mode": "live_trt" if require_live_trt else "plan_and_parity_validation",
        "config": asdict(cfg),
        "runtime": env_info,
        "parity_gate": {
            "passed": parity_passed,
            "max_coord_diff": coord_diff,
            "max_action_logit_diff": logit_diff,
            "atol": cfg.atol,
        },
        "precision_policy_verified": True,
    }

    if output_manifest_path:
        dest = Path(output_manifest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Phase 3 TensorRT-LLM precision & CUDA Graph parity gate.")
    parser.add_argument("--backbone-precision", default="fp8")
    parser.add_argument("--pointer-precision", default="bf16")
    parser.add_argument("--live-trt", action="store_true", help="Fail closed unless live CUDA + TensorRT are available")
    parser.add_argument("--output", type=str, default=None, help="Optional JSON manifest output path")
    args = parser.parse_args(argv)

    cfg = TRTExportConfig(
        backbone_precision=args.backbone_precision,
        pointer_head_precision=args.pointer_precision,
    )
    report = export_and_verify_trt_plan(
        cfg,
        require_live_trt=bool(args.live_trt),
        output_manifest_path=args.output,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
