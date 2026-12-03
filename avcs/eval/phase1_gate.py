"""Phase 1 Gate 1 Verification & Baseline Leaderboard Publisher.

Validates all Phase 1 Completion Gate criteria from the Pure-RGB VLA Roadmap:
1. Deterministic JSON & dict round-trip across all 10 desktop action primitives.
2. Zero-error stateful mock AceAgent lifecycle round-trip (start -> plan -> reset -> close).
3. Showdown-Clicks evaluation (real dev CSV if available, else explicit cleanroom synthetic).
4. ScreenSpot-Pro dense high-res pure-RGB evaluation (with <24px icon recall).
5. OSWorld-Verified 30-task strictly pure-RGB smoke rollout (accessibility tree disabled).
6. Publishes structured Gate 1 baseline leaderboard JSON.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from avcs.eval.osworld_runner import (
    OSWorldObservationContract,
    PureRGBOSWorldHTTPAdapter,
    generate_osworld_smoke_tasks,
    load_osworld_tasks,
    run_osworld_eval,
)
from avcs.eval.screenspot_pro import (
    generate_synthetic_screenspot_pro_suite,
    load_screenspot_pro,
    run_screenspot_pro,
)
from avcs.eval.showdown import (
    generate_synthetic_showdown_suite,
    load_showdown_clicks_dev,
    run_benchmark as run_showdown_benchmark,
    wilson_score_interval,
)
from avcs.models import LocalVAMClient
from avcs.os_io.computer import Observation
from avcs.protocol.actions import Action, ActionKind
from avcs.runtime.agent import AceAgent


PHASE1_ACTION_PRIMITIVES: List[ActionKind] = [
    ActionKind.LEFT_CLICK,
    ActionKind.RIGHT_CLICK,
    ActionKind.DOUBLE_CLICK,
    ActionKind.MOUSE_MOVE,
    ActionKind.LEFT_CLICK_DRAG,
    ActionKind.SCROLL,
    ActionKind.KEY,
    ActionKind.TYPE_TEXT,
    ActionKind.WAIT,
    ActionKind.STOP,
]

# Published reference baselines cited directly from the Ace / Showdown-Clicks-Dev card.
# Kept explicitly separated from local measured runs under `published_literature_baselines`.
PUBLISHED_SHOWDOWN_BASELINES: List[Dict[str, Any]] = [
    {"model": "ace-control-medium", "accuracy": 77.56, "latency_ms": 533, "source": "published_vendor_report"},
    {"model": "ace-control-small", "accuracy": 72.89, "latency_ms": 324, "source": "published_vendor_report"},
    {"model": "Operator", "accuracy": 64.27, "latency_ms": 6385, "source": "published_vendor_report"},
    {"model": "UI-TARS-72B-SFT", "accuracy": 54.40, "latency_ms": 1977, "source": "published_vendor_report"},
    {"model": "Claude 3.7 Sonnet", "accuracy": 53.68, "latency_ms": 9656, "source": "published_vendor_report"},
    {"model": "OmniParser V2 + GPT-4o", "accuracy": 51.71, "latency_ms": 12642, "source": "published_vendor_report"},
    {"model": "Qwen2.5-VL-72B-Instruct", "accuracy": 24.78, "latency_ms": 3790, "source": "published_vendor_report"},
    {"model": "GPT-4o", "accuracy": 5.21, "latency_ms": None, "source": "published_vendor_report"},
]


class _FastVLAClientAdapter:
    """Adapts the local checkpoint-backed VLA engine to AceAgent's VLA client contract."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine

    def act(
        self,
        frame: Any,
        instruction: str,
        width: int,
        height: int,
        **_: Any,
    ) -> Dict[str, Any]:
        return self.engine.act(
            image=frame,
            instruction=instruction,
            canvas_w=width,
            canvas_h=height,
        )


def verify_protocol_roundtrip() -> Dict[str, Any]:
    """Verifies deterministic JSON serialization and parsing across all 10 desktop primitives."""
    sample_payloads = {
        ActionKind.LEFT_CLICK: Action(kind=ActionKind.LEFT_CLICK, coordinate=(640, 400), confidence=0.95),
        ActionKind.RIGHT_CLICK: Action(kind=ActionKind.RIGHT_CLICK, coordinate=(120, 45), confidence=0.9),
        ActionKind.DOUBLE_CLICK: Action(kind=ActionKind.DOUBLE_CLICK, coordinate=(300, 220), confidence=0.9),
        ActionKind.MOUSE_MOVE: Action(kind=ActionKind.MOUSE_MOVE, coordinate=(800, 500)),
        ActionKind.LEFT_CLICK_DRAG: Action(
            kind=ActionKind.LEFT_CLICK_DRAG,
            start_coordinate=(200, 300),
            end_coordinate=(700, 300),
            duration=0.4,
        ),
        ActionKind.SCROLL: Action(kind=ActionKind.SCROLL, coordinate=(640, 400), scroll_delta=(0, -120)),
        ActionKind.KEY: Action(kind=ActionKind.KEY, keys=["ctrl", "s"]),
        ActionKind.TYPE_TEXT: Action(kind=ActionKind.TYPE_TEXT, text="hello world", press_enter=True),
        ActionKind.WAIT: Action(kind=ActionKind.WAIT, duration=0.5, reason="spinner active"),
        ActionKind.STOP: Action(kind=ActionKind.STOP, reason="goal verified"),
    }

    verified = 0
    for kind in PHASE1_ACTION_PRIMITIVES:
        act = sample_payloads[kind]
        j1 = act.to_json()
        restored = Action.from_json(j1)
        j2 = restored.to_json()
        if j1 != j2 or restored.kind != kind:
            raise AssertionError(f"Non-deterministic round-trip for {kind.value}: {j1} != {j2}")
        verified += 1

    return {"passed": True, "primitives_verified": verified}


def verify_mock_agent_lifecycle() -> Dict[str, Any]:
    """Verifies zero-error start -> plan -> reset -> plan -> close lifecycle on offline mock agent."""
    img = Image.new("RGB", (1280, 800), color=(240, 240, 245))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    obs = Observation(
        image_bytes=buf.getvalue(),
        format="jpeg",
        width=1280,
        height=800,
        native_width=1280,
        native_height=800,
    )

    client = LocalVAMClient(endpoint="http://127.0.0.1:0/v1", model="phase1-offline-mock", allow_offline_mock=True)
    agent = AceAgent(client=client)  # type: ignore[arg-type]
    session = agent.start(instruction="Click Save button", max_steps=10, dry_run=True)

    act1 = session.plan(obs)
    if session.step_count != 1 or not isinstance(act1, Action):
        raise AssertionError(f"Expected step_count==1 after first plan(), got {session.step_count}")

    session.reset()
    if session.step_count != 0 or session.is_closed:
        raise AssertionError("Session reset() failed to clear step_count or reopen state")

    act2 = session.plan(obs)
    if session.step_count != 1 or not isinstance(act2, Action):
        raise AssertionError("Session plan() after reset() failed")

    session.close()
    if not session.is_closed:
        raise AssertionError("Session close() did not mark session closed")

    closed_rejected = False
    try:
        session.plan(obs)
    except RuntimeError:
        closed_rejected = True
    if not closed_rejected:
        raise AssertionError("Closed session must reject further plan() calls")

    return {"passed": True, "errors": 0, "closed_guard_verified": True}


def load_phase1_config(config_path: str = "configs/phase1_eval.yaml") -> Dict[str, Any]:
    """Loads Phase 1 evaluation config schema (PyYAML when available, stdlib fallback)."""
    cfg_file = Path(config_path)
    if not cfg_file.exists():
        return {}
    raw_text = cfg_file.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]
        loaded = yaml.safe_load(raw_text)
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        # Lightweight fallback parser for nested Phase 1 YAML scalars
        root: Dict[str, Any] = {}
        stack: List[Tuple[int, Dict[str, Any]]] = [(-1, root)]
        for raw_line in raw_text.splitlines():
            line = raw_line.split("#", 1)[0].rstrip()
            if not line.strip() or line.lstrip().startswith("- "):
                continue
            indent = len(line) - len(line.lstrip())
            if ":" not in line:
                continue
            key, val = [s.strip() for s in line.split(":", 1)]
            while len(stack) > 1 and stack[-1][0] >= indent:
                stack.pop()
            cur = stack[-1][1]
            if not val:
                child: Dict[str, Any] = {}
                cur[key] = child
                stack.append((indent, child))
            else:
                v_clean = val.strip("\"'")
                if v_clean.lower() == "true":
                    cur[key] = True
                elif v_clean.lower() == "false":
                    cur[key] = False
                else:
                    try:
                        cur[key] = float(v_clean) if "." in v_clean else int(v_clean)
                    except ValueError:
                        cur[key] = v_clean
        return root


def run_phase1_gate(
    output_path: str = "benchmarks/results/phase1_gate1_leaderboard.json",
    showdown_limit: int = 557,
    screenspot_limit: int = 30,
    osworld_tasks_limit: int = 30,
    smoke: bool = False,
    config_path: str = "configs/phase1_eval.yaml",
    checkpoint_path: Optional[str] = None,
    openvino_dir: Optional[str] = None,
    ov_device: str = "CPU",
    osworld_server_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Runs complete Phase 1 Gate 1 checks and persists the baseline leaderboard artifact."""
    cfg = load_phase1_config(config_path)
    obs_cfg = cfg.get("observation", {}) if isinstance(cfg.get("observation"), dict) else {}
    bench_cfg = cfg.get("benchmarks", {}) if isinstance(cfg.get("benchmarks"), dict) else {}
    sd_cfg = bench_cfg.get("showdown_clicks", {}) if isinstance(bench_cfg.get("showdown_clicks"), dict) else {}
    ss_cfg = bench_cfg.get("screenspot_pro", {}) if isinstance(bench_cfg.get("screenspot_pro"), dict) else {}
    osw_cfg = bench_cfg.get("osworld_verified", {}) if isinstance(bench_cfg.get("osworld_verified"), dict) else {}

    if not smoke:
        required_sources = {
            "Showdown-Clicks RGB dataset": Path(str(sd_cfg.get("data_path", "data/showdown-clicks-dev/data.csv"))).is_file(),
            "ScreenSpot-Pro annotations": any(
                Path(str(ss_cfg.get("data_dir", "data/screenspot-pro"))).rglob("*.json*")
            ),
            "OSWorld-Verified task manifest": any(
                Path(str(osw_cfg.get("manifest_dir", "data/osworld-verified"))).rglob("*.json")
            ),
        }
        missing_sources = [name for name, available in required_sources.items() if not available]
        if missing_sources:
            raise FileNotFoundError(
                "Full Phase 1 Gate 1 requires genuine benchmark assets; missing: "
                + ", ".join(missing_sources)
                + ". Use --smoke only for synthetic harness diagnostics."
            )

    tolerance_px = float(sd_cfg.get("tolerance_px", 15.0))
    if smoke:
        showdown_limit = min(showdown_limit, 30)
        screenspot_limit = min(screenspot_limit, 12)
        osworld_tasks_limit = min(osworld_tasks_limit, 30)

    proto_res = verify_protocol_roundtrip()
    lifecycle_res = verify_mock_agent_lifecycle()
    contract = OSWorldObservationContract(
        observation_mode=str(obs_cfg.get("mode", "pure_rgb")),
        use_a11y_tree=bool(obs_cfg.get("use_a11y_tree", False) or osw_cfg.get("disable_a11y_tree") is False),
        use_dom=bool(obs_cfg.get("use_dom", False) or osw_cfg.get("disable_dom") is False),
        use_ocr=bool(obs_cfg.get("use_ocr", False)),
    )

    if checkpoint_path:
        if openvino_dir and not Path(openvino_dir).is_dir():
            raise FileNotFoundError(f"OpenVINO IR directory not found: {openvino_dir}")
        from avcs.runtime.vla_engine import FastVLAInferenceEngine

        engine = FastVLAInferenceEngine.from_checkpoint(
            checkpoint_path,
            dry_run=False,
            openvino_dir=openvino_dir,
            ov_device=ov_device,
        )
        if not engine.checkpoint_loaded:
            raise RuntimeError(f"VLA checkpoint was not loaded: {checkpoint_path}")
        agent = AceAgent(vla_client=_FastVLAClientAdapter(engine))
        checkpoint_sha256 = hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest()
        evaluation_model = {
            "backend": engine.model_backend,
            "mode": "trained_checkpoint",
            "trained_vla_checkpoint_loaded": True,
            "checkpoint_path": str(Path(checkpoint_path)),
            "checkpoint_sha256": checkpoint_sha256,
            "openvino_dir": openvino_dir,
            "openvino_device": ov_device if openvino_dir else None,
            "compiled_devices": getattr(engine.model, "compiled_devices", None),
            "coordinate_strategy": engine.coord_strategy,
            "scope": "local checkpoint-backed VLA inference; benchmark only, no actuation",
        }
    else:
        client = LocalVAMClient(endpoint="http://127.0.0.1:0/v1", model="phase1-offline-baseline", allow_offline_mock=True)
        agent = AceAgent(client=client)  # type: ignore[arg-type]
        evaluation_model = {
            "backend": "LocalVAMClient",
            "mode": "offline_mock",
            "trained_vla_checkpoint_loaded": False,
            "scope": "protocol and benchmark-harness plumbing only; not a VLA baseline",
        }

    showdown_csv = Path(str(sd_cfg.get("data_path", "data/showdown-clicks-dev/data.csv")))
    if showdown_csv.exists():
        sd_samples = load_showdown_clicks_dev(str(showdown_csv), limit=showdown_limit)
        sd_source = str(showdown_csv)
    else:
        sd_samples = generate_synthetic_showdown_suite(count=min(showdown_limit, 50 if not smoke else 30))
        sd_source = "cleanroom_synthetic"
    if evaluation_model["trained_vla_checkpoint_loaded"] and any(not sample.image_bytes for sample in sd_samples):
        missing = sum(not sample.image_bytes for sample in sd_samples)
        raise RuntimeError(
            f"Checkpoint-backed Showdown evaluation requires local RGB images; "
            f"{missing}/{len(sd_samples)} samples have no image bytes"
        )
    sd_report = run_showdown_benchmark(agent=agent, samples=sd_samples, tolerance_px=tolerance_px)
    sd_report["dataset_source"] = sd_source
    sd_report.pop("results", None)

    ss_dir = Path(str(ss_cfg.get("data_dir", "data/screenspot-pro")))
    if ss_dir.exists() and list(ss_dir.rglob("*.json*")):
        ss_samples = load_screenspot_pro(str(ss_dir), limit=screenspot_limit)
        ss_source = str(ss_dir)
    else:
        ss_samples = generate_synthetic_screenspot_pro_suite(count=screenspot_limit)
        ss_source = "cleanroom_synthetic"
    ss_report = run_screenspot_pro(agent=agent, samples=ss_samples, tolerance_px=float(ss_cfg.get("tolerance_px", tolerance_px)))
    ss_report["dataset_source"] = ss_source
    ss_report.pop("results", None)

    osw_dir = Path(str(osw_cfg.get("manifest_dir", "data/osworld-verified")))
    if osw_dir.exists() and list(osw_dir.rglob("*.json")):
        osw_tasks = load_osworld_tasks(str(osw_dir), limit=osworld_tasks_limit)
        osw_source = str(osw_dir)
    else:
        osw_tasks = generate_osworld_smoke_tasks(count=osworld_tasks_limit)
        osw_source = "cleanroom_synthetic_smoke"
    rollout_log = str(Path(output_path).parent / "phase1_osworld_smoke_rollouts.jsonl")
    osw_env = (
        PureRGBOSWorldHTTPAdapter(server_url=osworld_server_url, contract=contract)
        if osworld_server_url
        else None
    )
    osw_report = run_osworld_eval(
        agent=agent,
        tasks=osw_tasks,
        env=osw_env,
        contract=contract,
        rollout_log_path=rollout_log,
        max_steps_override=int(osw_cfg.get("max_steps_per_task", 15)),
    )
    osw_report["dataset_source"] = osw_source
    osw_report["evaluation_mode"] = "live_osworld_vm" if osw_env is not None else "offline_mock"
    if osworld_server_url:
        osw_report["osworld_server_url"] = osworld_server_url
    osw_report.pop("tasks", None)

    harness_passed = bool(
        proto_res["passed"]
        and lifecycle_res["passed"]
        and osw_report["error_count"] == 0
        and osw_report["deterministic_reset_rate"] == 100.0
        and osw_report["env_flags"]["require_a11y_tree"] is False
    )
    gate_cfg = cfg.get("gate1", {}) if isinstance(cfg.get("gate1"), dict) else {}
    min_sd_raw = float(gate_cfg.get("min_showdown_accuracy", 0.65))
    min_sd_acc = min_sd_raw * 100.0 if 0.0 < min_sd_raw <= 1.0 else min_sd_raw
    sd_strict_acc = float(sd_report.get("strict_accuracy", 0.0))
    accuracy_gate_passed = bool(sd_strict_acc >= min_sd_acc)
    latency_gate_passed, sd_p95_ms, max_p95_ms = _evaluate_latency_gate(sd_report, gate_cfg)
    gate1_blockers: List[str] = []
    if smoke:
        gate1_blockers.append("CI smoke mode does not satisfy the full Phase 1 benchmark gate")
    if not evaluation_model["trained_vla_checkpoint_loaded"]:
        gate1_blockers.append("no trained local VLA checkpoint was evaluated")
    if sd_source == "cleanroom_synthetic":
        gate1_blockers.append("Showdown-Clicks real dev data was unavailable")
    if ss_source == "cleanroom_synthetic":
        gate1_blockers.append("ScreenSpot-Pro real evaluation data was unavailable")
    if osw_source == "cleanroom_synthetic_smoke":
        gate1_blockers.append("OSWorld-Verified real task manifest was unavailable")
    elif osw_report.get("evaluation_mode") == "offline_mock":
        gate1_blockers.append(
            "OSWorld-Verified used offline_mock rather than a live Pure-RGB VM (--osworld-server-url)"
        )
    if not harness_passed:
        gate1_blockers.append("one or more protocol, lifecycle, or pure-RGB harness checks failed")
    if not accuracy_gate_passed:
        gate1_blockers.append("Showdown accuracy did not clear the configured threshold")
    if not latency_gate_passed:
        if sd_p95_ms is None:
            gate1_blockers.append("Showdown P95 latency is missing or non-finite")
        else:
            gate1_blockers.append(
                f"Showdown P95 latency {sd_p95_ms:.1f} ms exceeded the {max_p95_ms:.1f} ms real-time target"
            )
    gate_passed = not gate1_blockers

    out = Path(output_path)
    existing_zero_shot: Optional[Dict[str, Any]] = None
    existing_local_server: Optional[Dict[str, Any]] = None
    existing_checkpoint_runs: Optional[Dict[str, Any]] = None
    existing_historical_mock: Optional[Dict[str, Any]] = None
    if out.exists():
        try:
            prev = _load_json_strict(out)
            if isinstance(prev, dict):
                prev_measured = prev.get("measured_local", {})
                if isinstance(prev_measured, dict):
                    existing_zero_shot = prev_measured.get("zero_shot_baselines")
                    existing_local_server = prev_measured.get("local_server_runs")
                    existing_checkpoint_runs = prev_measured.get("trained_checkpoint_runs")
                existing_historical_mock = prev.get("historical_offline_mock_diagnostics")
        except Exception:
            existing_zero_shot = None
            existing_local_server = None
            existing_checkpoint_runs = None
            existing_historical_mock = None

    measured_local: Dict[str, Any] = {
        "showdown_clicks": sd_report,
        "screenspot_pro": ss_report,
        "osworld_verified_smoke": osw_report,
    }
    if isinstance(existing_zero_shot, dict) and existing_zero_shot:
        measured_local["zero_shot_baselines"] = existing_zero_shot
    if isinstance(existing_local_server, dict) and existing_local_server:
        measured_local["local_server_runs"] = existing_local_server
    if isinstance(existing_checkpoint_runs, dict) and existing_checkpoint_runs:
        measured_local["trained_checkpoint_runs"] = existing_checkpoint_runs

    leaderboard: Dict[str, Any] = {
        "phase": "phase1_gate1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gate1_passed": gate_passed,
        "harness_smoke_passed": harness_passed,
        "accuracy_gate_passed": accuracy_gate_passed,
        "latency_gate_passed": latency_gate_passed,
        "smoke": bool(smoke),
        "evaluation_model": evaluation_model,
        "gate1_blockers": gate1_blockers,
        "config_path": config_path if cfg else None,
        "observation_contract": contract.to_env_flags(),
        "checks": {
            "protocol_roundtrip": proto_res,
            "mock_agent_lifecycle": lifecycle_res,
        },
        "measured_local": measured_local,
        "published_literature_baselines": PUBLISHED_SHOWDOWN_BASELINES,
    }
    if isinstance(existing_historical_mock, dict) and existing_historical_mock:
        leaderboard["historical_offline_mock_diagnostics"] = existing_historical_mock

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(leaderboard, f, indent=2, allow_nan=False)
    return leaderboard


_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"Invalid non-finite JSON constant: {constant!r}")


def _load_json_strict(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)


def _validate_finite_float(value: Any, name: str, *, min_val: Optional[float] = None, max_val: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected numeric {name}, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"Non-finite value for {name}: {value!r}")
    if min_val is not None and num < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {num}")
    if max_val is not None and num > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {num}")
    return num


def _validate_ci_pair(value: Any, name: str) -> Optional[List[float]]:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"Expected 2-element CI list for {name}, got {value!r}")
    lo = _validate_finite_float(value[0], f"{name}[0]", min_val=0.0, max_val=100.0)
    hi = _validate_finite_float(value[1], f"{name}[1]", min_val=0.0, max_val=100.0)
    if lo > hi:
        raise ValueError(f"Inverted confidence interval for {name}: [{lo}, {hi}]")
    return [round(lo, 2), round(hi, 2)]


def _evaluate_latency_gate(sd_report: Dict[str, Any], gate_cfg: Dict[str, Any]) -> Tuple[bool, Optional[float], float]:
    raw_max = gate_cfg.get("max_latency_p95_ms", 350.0)
    max_p95_ms = _validate_finite_float(raw_max, "max_latency_p95_ms")
    if max_p95_ms <= 0.0:
        raise ValueError(f"max_latency_p95_ms must be > 0, got {max_p95_ms}")
    raw_p95 = sd_report.get("latency_p95_ms")
    if isinstance(raw_p95, bool) or not isinstance(raw_p95, (int, float)):
        return False, None, max_p95_ms
    p95 = float(raw_p95)
    if not math.isfinite(p95) or p95 < 0.0:
        return False, None, max_p95_ms
    return bool(p95 <= max_p95_ms), p95, max_p95_ms


def _is_pure_rgb_flags(flags: Any) -> bool:
    if not isinstance(flags, dict):
        return False
    return (
        flags.get("observation_type") == "screenshot"
        and flags.get("require_a11y_tree") is False
        and flags.get("require_terminal") is False
        and flags.get("use_dom") is False
        and flags.get("use_ocr") is False
    )


def _normalize_showdown_report(
    raw: Dict[str, Any],
    *,
    report_path: str,
    dataset_source: str,
    tolerance_px: float,
) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Showdown report JSON must be an object")

    raw_total = raw.get("total_samples", raw.get("sample_count"))
    if isinstance(raw_total, bool) or not isinstance(raw_total, int) or raw_total <= 0:
        raise ValueError(f"Showdown report requires positive integer total_samples/sample_count, got {raw_total!r}")
    total_samples = int(raw_total)

    if "primary_accuracy_percent" in raw or "primary_hits" in raw:
        if "primary_hits" not in raw or "primary_accuracy_percent" not in raw:
            raise ValueError("Showdown report must include both primary_hits and primary_accuracy_percent")
        strict_hits = raw["primary_hits"]
        if isinstance(strict_hits, bool) or not isinstance(strict_hits, int) or not (0 <= strict_hits <= total_samples):
            raise ValueError(f"Invalid primary_hits={strict_hits!r} for total_samples={total_samples}")
        strict_acc = _validate_finite_float(raw["primary_accuracy_percent"], "primary_accuracy_percent", min_val=0.0, max_val=100.0)
        hits_15px = raw.get("secondary_hits_15px", strict_hits)
        if isinstance(hits_15px, bool) or not isinstance(hits_15px, int) or not (0 <= hits_15px <= total_samples):
            raise ValueError(f"Invalid secondary_hits_15px={hits_15px!r} for total_samples={total_samples}")
        acc_15px = _validate_finite_float(
            raw.get("secondary_accuracy_15px_percent", (hits_15px / total_samples) * 100.0),
            "secondary_accuracy_15px_percent",
            min_val=0.0,
            max_val=100.0,
        )
        strict_wilson = _validate_ci_pair(raw.get("primary_wilson_95_ci"), "primary_wilson_95_ci")
        strict_boot = _validate_ci_pair(raw.get("primary_bootstrap_95_ci"), "primary_bootstrap_95_ci")
        wilson_15px = _validate_ci_pair(raw.get("secondary_wilson_95_ci_15px"), "secondary_wilson_95_ci_15px")
        boot_15px = _validate_ci_pair(raw.get("secondary_bootstrap_95_ci_15px"), "secondary_bootstrap_95_ci_15px")
    elif "strict_accuracy" in raw or "strict_hits" in raw:
        if "strict_hits" not in raw or "strict_accuracy" not in raw:
            raise ValueError("Showdown report must include both strict_hits and strict_accuracy")
        strict_hits = raw["strict_hits"]
        if isinstance(strict_hits, bool) or not isinstance(strict_hits, int) or not (0 <= strict_hits <= total_samples):
            raise ValueError(f"Invalid strict_hits={strict_hits!r} for sample_count={total_samples}")
        strict_acc = _validate_finite_float(raw["strict_accuracy"], "strict_accuracy", min_val=0.0, max_val=100.0)
        hits_15px = raw.get("hits", strict_hits)
        if isinstance(hits_15px, bool) or not isinstance(hits_15px, int) or not (0 <= hits_15px <= total_samples):
            raise ValueError(f"Invalid hits={hits_15px!r} for sample_count={total_samples}")
        acc_15px = _validate_finite_float(
            raw.get("accuracy", (hits_15px / total_samples) * 100.0),
            "accuracy",
            min_val=0.0,
            max_val=100.0,
        )
        strict_wilson = _validate_ci_pair(raw.get("strict_wilson_95_ci"), "strict_wilson_95_ci")
        strict_boot = _validate_ci_pair(raw.get("strict_bootstrap_95_ci"), "strict_bootstrap_95_ci")
        wilson_15px = _validate_ci_pair(raw.get("wilson_95_ci"), "wilson_95_ci")
        boot_15px = _validate_ci_pair(raw.get("bootstrap_95_ci"), "bootstrap_95_ci")
    else:
        raise ValueError("Showdown report does not contain recognized strict/primary accuracy fields")

    if hits_15px < strict_hits:
        raise ValueError(
            f"Showdown report hit count contradiction: tolerant hits ({hits_15px}) < strict hits ({strict_hits})"
        )

    expected_strict_acc = (strict_hits / total_samples) * 100.0
    if abs(strict_acc - expected_strict_acc) > 0.1:
        raise ValueError(
            f"Showdown report strict accuracy mismatch: {strict_acc:.2f}% vs "
            f"{strict_hits}/{total_samples} ({expected_strict_acc:.2f}%)"
        )
    expected_15px_acc = (hits_15px / total_samples) * 100.0
    if abs(acc_15px - expected_15px_acc) > 0.1:
        raise ValueError(
            f"Showdown report 15px accuracy mismatch: {acc_15px:.2f}% vs "
            f"{hits_15px}/{total_samples} ({expected_15px_acc:.2f}%)"
        )

    if "tolerance_px" in raw and raw["tolerance_px"] is not None:
        resolved_tolerance_px = _validate_finite_float(raw["tolerance_px"], "tolerance_px", min_val=0.0)
    else:
        resolved_tolerance_px = _validate_finite_float(tolerance_px, "tolerance_px", min_val=0.0)

    if "results" in raw and raw["results"] is not None:
        results = raw["results"]
        if not isinstance(results, list):
            raise ValueError(f"Showdown report results must be a list, got {type(results).__name__}")
        if len(results) != total_samples:
            raise ValueError(
                f"Showdown report results length ({len(results)}) does not match total_samples ({total_samples})"
            )
        if not all(isinstance(r, dict) for r in results):
            raise ValueError("Showdown report results entries must all be JSON objects")

        strict_key: Optional[str] = None
        for candidate in ("hit_strict", "strict_hit"):
            if any(candidate in r for r in results):
                strict_key = candidate
                break
        if strict_key is not None:
            observed_strict = 0
            for idx, item in enumerate(results):
                val = item.get(strict_key)
                if not isinstance(val, bool):
                    raise ValueError(f"Showdown report results[{idx}][{strict_key!r}] must be a boolean, got {val!r}")
                if val:
                    observed_strict += 1
            if observed_strict != strict_hits:
                raise ValueError(
                    f"Showdown report strict hits mismatch: summary={strict_hits} vs results={observed_strict}"
                )

        tol_key: Optional[str] = None
        for candidate in ("hit_at_15px", "hit"):
            if any(candidate in r for r in results):
                tol_key = candidate
                break
        if tol_key is not None:
            observed_15 = 0
            for idx, item in enumerate(results):
                val = item.get(tol_key)
                if not isinstance(val, bool):
                    raise ValueError(f"Showdown report results[{idx}][{tol_key!r}] must be a boolean, got {val!r}")
                if strict_key is not None and item[strict_key] and not val:
                    raise ValueError(
                        f"Showdown report results[{idx}] has {strict_key}=True but {tol_key}=False"
                    )
                if val:
                    observed_15 += 1
            if observed_15 != hits_15px:
                raise ValueError(
                    f"Showdown report 15px hits mismatch: summary={hits_15px} vs results={observed_15}"
                )

    if strict_wilson is None:
        lo, hi = wilson_score_interval(strict_hits, total_samples, confidence=0.95)
        strict_wilson = [round(lo * 100.0, 2), round(hi * 100.0, 2)]
    if wilson_15px is None:
        lo, hi = wilson_score_interval(hits_15px, total_samples, confidence=0.95)
        wilson_15px = [round(lo * 100.0, 2), round(hi * 100.0, 2)]

    latencies: Dict[str, Optional[float]] = {}
    for key in ("latency_p50_ms", "latency_p90_ms", "latency_p95_ms", "latency_p99_ms", "latency_mean_ms"):
        if key in raw and raw[key] is not None:
            latencies[key] = round(_validate_finite_float(raw[key], key, min_val=0.0), 1)
        else:
            latencies[key] = None

    sha_raw = raw.get("checkpoint_sha256")
    sha_norm = sha_raw.strip().lower() if isinstance(sha_raw, str) and _SHA256_RE.match(sha_raw.strip()) else sha_raw
    runtime_meta = copy.deepcopy(raw.get("runtime_metadata")) if isinstance(raw.get("runtime_metadata"), dict) else {}

    normalized: Dict[str, Any] = {
        "benchmark": str(raw.get("benchmark") or "generalagents/showdown-clicks-dev"),
        "evaluation_type": str(raw.get("evaluation_type") or "unknown"),
        "model": raw.get("model"),
        "sample_count": total_samples,
        "tolerance_px": resolved_tolerance_px,
        "hits": hits_15px,
        "strict_hits": strict_hits,
        "accuracy": round(acc_15px, 2),
        "strict_accuracy": round(strict_acc, 2),
        "wilson_95_ci": wilson_15px,
        "bootstrap_95_ci": boot_15px,
        "strict_wilson_95_ci": strict_wilson,
        "strict_bootstrap_95_ci": strict_boot,
        "latency_p50_ms": latencies["latency_p50_ms"],
        "latency_p90_ms": latencies["latency_p90_ms"],
        "latency_p95_ms": latencies["latency_p95_ms"],
        "latency_p99_ms": latencies["latency_p99_ms"],
        "latency_mean_ms": latencies["latency_mean_ms"],
        "dataset_source": str(raw.get("dataset_source") or dataset_source),
        "source_report_path": Path(report_path).as_posix(),
        "checkpoint_path": raw.get("checkpoint_path"),
        "checkpoint_sha256": sha_norm,
        "runtime_metadata": runtime_meta,
    }
    return normalized


def integrate_showdown_report(
    report_path: str,
    leaderboard_path: str = "benchmarks/results/phase1_gate1_leaderboard.json",
    output_path: Optional[str] = None,
    config_path: str = "configs/phase1_eval.yaml",
    dataset_source: Optional[str] = None,
) -> Dict[str, Any]:
    """Integrates a completed Showdown-Clicks report JSON into the canonical Gate 1 leaderboard.

    Preserves checkpoint SHA-256, runtime backend/compiled devices, Wilson/bootstrap CIs,
    and P50/P90/P95/P99 latencies, archives any prior offline_mock measurements without
    silently deleting them, and keeps Gate 1 fail-closed when ScreenSpot-Pro/OSWorld-Verified
    remain absent or accuracy/latency targets are missed.
    """
    src_report_file = Path(report_path)
    if not src_report_file.is_file():
        raise FileNotFoundError(f"Showdown report JSON not found: {report_path}")

    raw_report = _load_json_strict(src_report_file)
    cfg = load_phase1_config(config_path)
    obs_cfg = cfg.get("observation", {}) if isinstance(cfg.get("observation"), dict) else {}
    bench_cfg = cfg.get("benchmarks", {}) if isinstance(cfg.get("benchmarks"), dict) else {}
    sd_cfg = bench_cfg.get("showdown_clicks", {}) if isinstance(bench_cfg.get("showdown_clicks"), dict) else {}
    gate_cfg = cfg.get("gate1", {}) if isinstance(cfg.get("gate1"), dict) else {}

    resolved_dataset_source = dataset_source or str(sd_cfg.get("data_path", "data/showdown-clicks-dev/data.csv"))
    tolerance_px = _validate_finite_float(sd_cfg.get("tolerance_px", 15.0), "tolerance_px", min_val=0.0)
    expected_sd_samples = int(sd_cfg.get("max_samples", 557))

    sd_entry = _normalize_showdown_report(
        raw_report,
        report_path=report_path,
        dataset_source=resolved_dataset_source,
        tolerance_px=tolerance_px,
    )

    lb_file = Path(leaderboard_path)
    prev: Dict[str, Any] = {}
    if lb_file.is_file():
        loaded_prev = _load_json_strict(lb_file)
        if isinstance(loaded_prev, dict):
            prev = loaded_prev

    prev_measured = prev.get("measured_local", {}) if isinstance(prev.get("measured_local"), dict) else {}
    prev_eval_model = prev.get("evaluation_model", {}) if isinstance(prev.get("evaluation_model"), dict) else {}
    prev_checks = prev.get("checks", {}) if isinstance(prev.get("checks"), dict) else {}

    # Archive existing offline_mock diagnostics verbatim if not already preserved.
    historical_mock = prev.get("historical_offline_mock_diagnostics")
    if not isinstance(historical_mock, dict) and prev_eval_model.get("mode") == "offline_mock":
        historical_mock = {
            "preserved_from_timestamp_utc": prev.get("timestamp_utc"),
            "evaluation_model": copy.deepcopy(prev_eval_model),
            "showdown_clicks": copy.deepcopy(prev_measured.get("showdown_clicks")),
            "screenspot_pro": copy.deepcopy(prev_measured.get("screenspot_pro")),
            "osworld_verified_smoke": copy.deepcopy(prev_measured.get("osworld_verified_smoke")),
            "note": (
                "Historical offline_mock baseline metrics preserved verbatim when integrating "
                "trained checkpoint Showdown-Clicks evaluation."
            ),
        }

    ss_report = copy.deepcopy(prev_measured.get("screenspot_pro")) if isinstance(prev_measured.get("screenspot_pro"), dict) else None
    osw_report = (
        copy.deepcopy(prev_measured.get("osworld_verified_smoke"))
        if isinstance(prev_measured.get("osworld_verified_smoke"), dict)
        else None
    )
    if prev_eval_model.get("mode") == "offline_mock":
        if ss_report is not None and "evaluation_mode" not in ss_report:
            ss_report["evaluation_mode"] = "offline_mock"
            if prev.get("timestamp_utc") and "recorded_timestamp_utc" not in ss_report:
                ss_report["recorded_timestamp_utc"] = prev.get("timestamp_utc")
        if osw_report is not None and "evaluation_mode" not in osw_report:
            osw_report["evaluation_mode"] = "offline_mock"
            if prev.get("timestamp_utc") and "recorded_timestamp_utc" not in osw_report:
                osw_report["recorded_timestamp_utc"] = prev.get("timestamp_utc")

    runtime_meta = sd_entry.get("runtime_metadata", {})
    sha = sd_entry.get("checkpoint_sha256")
    valid_sha = isinstance(sha, str) and bool(_SHA256_RE.match(sha))
    eval_type = sd_entry.get("evaluation_type", "unknown")
    checkpoint_loaded = bool(
        eval_type == "trained_checkpoint"
        and valid_sha
        and runtime_meta.get("checkpoint_loaded", True) is True
    )
    backend = str(runtime_meta.get("model_backend") or runtime_meta.get("backend") or "unknown")
    evaluation_model: Dict[str, Any] = {
        "model": sd_entry.get("model"),
        "backend": backend,
        "mode": eval_type,
        "trained_vla_checkpoint_loaded": checkpoint_loaded,
        "checkpoint_path": sd_entry.get("checkpoint_path"),
        "checkpoint_sha256": sha,
        "engine_device": runtime_meta.get("engine_device"),
        "openvino_device": runtime_meta.get("ov_device") or runtime_meta.get("requested_openvino_device"),
        "compiled_devices": runtime_meta.get("compiled_devices"),
        "precision": runtime_meta.get("precision"),
        "scope": (
            "Showdown-Clicks evaluation integrated from local report; "
            "ScreenSpot-Pro and OSWorld-Verified remain cleanroom/offline_mock diagnostics until real manifests are evaluated."
        ),
    }

    observation_contract = prev.get("observation_contract")
    if not isinstance(observation_contract, dict):
        observation_contract = OSWorldObservationContract(
            observation_mode=str(obs_cfg.get("mode", "pure_rgb")),
            use_a11y_tree=bool(obs_cfg.get("use_a11y_tree", False)),
            use_dom=bool(obs_cfg.get("use_dom", False)),
            use_ocr=bool(obs_cfg.get("use_ocr", False)),
        ).to_env_flags()

    pure_rgb_ok = _is_pure_rgb_flags(observation_contract)
    proto_ok = bool(prev_checks.get("protocol_roundtrip", {}).get("passed", False))
    lifecycle_ok = bool(prev_checks.get("mock_agent_lifecycle", {}).get("passed", False))
    osw_ok = bool(
        osw_report
        and osw_report.get("error_count") == 0
        and osw_report.get("deterministic_reset_rate") == 100.0
        and _is_pure_rgb_flags(osw_report.get("env_flags"))
    )
    harness_passed = bool(proto_ok and lifecycle_ok and osw_ok and pure_rgb_ok)

    min_sd_raw = _validate_finite_float(gate_cfg.get("min_showdown_accuracy", 0.65), "min_showdown_accuracy", min_val=0.0, max_val=100.0)
    min_sd_acc = min_sd_raw * 100.0 if 0.0 < min_sd_raw <= 1.0 else min_sd_raw
    sd_strict_acc = float(sd_entry["strict_accuracy"])
    accuracy_gate_passed = bool(sd_strict_acc >= min_sd_acc)
    latency_gate_passed, sd_p95_ms, max_p95_ms = _evaluate_latency_gate(sd_entry, gate_cfg)

    gate1_blockers: List[str] = []
    if not checkpoint_loaded:
        if eval_type != "trained_checkpoint":
            gate1_blockers.append(f"Showdown evaluation mode is {eval_type!r}, not 'trained_checkpoint'")
        elif not valid_sha:
            gate1_blockers.append("Showdown checkpoint report is missing a valid 64-character SHA-256")
        else:
            gate1_blockers.append("no trained local VLA checkpoint was loaded for Showdown evaluation")

    if sd_entry["sample_count"] < expected_sd_samples:
        gate1_blockers.append(
            f"Showdown-Clicks evaluated {sd_entry['sample_count']}/{expected_sd_samples} required samples"
        )
    if sd_entry["dataset_source"] in ("", "cleanroom_synthetic", "synthetic"):
        gate1_blockers.append("Showdown-Clicks real dev data was unavailable")

    if not ss_report:
        gate1_blockers.append("ScreenSpot-Pro real evaluation report is absent")
    elif ss_report.get("dataset_source") in (None, "", "cleanroom_synthetic") or ss_report.get("evaluation_mode") == "offline_mock":
        gate1_blockers.append(
            "ScreenSpot-Pro remains cleanroom_synthetic/offline_mock; real checkpoint-backed evaluation is unavailable"
        )

    if not osw_report:
        gate1_blockers.append("OSWorld-Verified real evaluation report is absent")
    elif osw_report.get("dataset_source") in (None, "", "cleanroom_synthetic_smoke", "cleanroom_synthetic") or osw_report.get("evaluation_mode") == "offline_mock":
        gate1_blockers.append(
            "OSWorld-Verified remains cleanroom_synthetic_smoke/offline_mock; real verified VM task runs are unavailable"
        )

    if not pure_rgb_ok:
        gate1_blockers.append("Pure-RGB observation contract violation detected in leaderboard flags")
    if not harness_passed:
        gate1_blockers.append("one or more protocol, lifecycle, or pure-RGB harness checks failed or were not recorded")
    if not accuracy_gate_passed:
        gate1_blockers.append(
            f"Showdown strict accuracy {sd_strict_acc:.2f}% did not clear the {min_sd_acc:.1f}% threshold"
        )
    if not latency_gate_passed:
        if sd_p95_ms is None:
            gate1_blockers.append("Showdown P95 latency is missing or non-finite")
        else:
            gate1_blockers.append(
                f"Showdown P95 latency {sd_p95_ms:.1f} ms exceeded the {max_p95_ms:.1f} ms real-time target"
            )

    gate_passed = not gate1_blockers

    measured_local: Dict[str, Any] = {
        "showdown_clicks": sd_entry,
    }
    if ss_report is not None:
        measured_local["screenspot_pro"] = ss_report
    if osw_report is not None:
        measured_local["osworld_verified_smoke"] = osw_report

    existing_zero_shot = prev_measured.get("zero_shot_baselines")
    if isinstance(existing_zero_shot, dict) and existing_zero_shot:
        measured_local["zero_shot_baselines"] = copy.deepcopy(existing_zero_shot)

    existing_local_server = prev_measured.get("local_server_runs")
    if isinstance(existing_local_server, dict) and existing_local_server:
        measured_local["local_server_runs"] = copy.deepcopy(existing_local_server)

    checkpoint_runs: Dict[str, Any] = {}
    if isinstance(prev_measured.get("trained_checkpoint_runs"), dict):
        checkpoint_runs = copy.deepcopy(prev_measured["trained_checkpoint_runs"])
    if eval_type == "trained_checkpoint":
        run_key = str(sd_entry.get("model") or Path(report_path).stem)
        checkpoint_runs[run_key] = {k: v for k, v in raw_report.items() if k != "results"}
    if checkpoint_runs:
        measured_local["trained_checkpoint_runs"] = checkpoint_runs

    leaderboard: Dict[str, Any] = {
        "phase": "phase1_gate1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gate1_passed": gate_passed,
        "harness_smoke_passed": harness_passed,
        "accuracy_gate_passed": accuracy_gate_passed,
        "latency_gate_passed": latency_gate_passed,
        "smoke": False,
        "evaluation_model": evaluation_model,
        "gate1_blockers": gate1_blockers,
        "config_path": prev.get("config_path") or (config_path if cfg else None),
        "observation_contract": observation_contract,
        "checks": prev_checks if prev_checks else {},
        "measured_local": measured_local,
        "published_literature_baselines": prev.get("published_literature_baselines", PUBLISHED_SHOWDOWN_BASELINES),
    }
    if isinstance(historical_mock, dict):
        leaderboard["historical_offline_mock_diagnostics"] = historical_mock
    leaderboard["artifact_note"] = (
        f"Integrated {Path(report_path).as_posix()} ({sd_entry['sample_count']} samples) into canonical Gate 1 leaderboard. "
        "Historical offline_mock baseline metrics are preserved under historical_offline_mock_diagnostics; "
        "Gate 1 remains fail-closed while real ScreenSpot-Pro/OSWorld-Verified runs are absent or accuracy/latency targets are missed."
    )

    dest = Path(output_path or leaderboard_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(leaderboard, indent=2, allow_nan=False), encoding="utf-8")
    return leaderboard


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 Gate 1 Verification & Publish Leaderboard JSON")
    parser.add_argument("--output", type=str, default="benchmarks/results/phase1_gate1_leaderboard.json")
    parser.add_argument("--showdown-limit", type=int, default=557)
    parser.add_argument("--screenspot-limit", type=int, default=30)
    parser.add_argument("--osworld-limit", type=int, default=30)
    parser.add_argument("--smoke", action="store_true", help="Run fast CI smoke sizes across all harnesses")
    parser.add_argument("--checkpoint", type=str, default=None, help="Evaluate an explicit trained local VLA checkpoint")
    parser.add_argument("--openvino-dir", type=str, default=None, help="OpenVINO IR directory used with --checkpoint")
    parser.add_argument("--ov-device", type=str, default="CPU", help="OpenVINO device (CPU, GPU, AUTO)")
    parser.add_argument(
        "--osworld-server-url",
        type=str,
        default=None,
        help="Live OSWorld Pure-RGB VM HTTP server URL (e.g. http://127.0.0.1:5000)",
    )
    parser.add_argument(
        "--integrate-showdown-report",
        type=str,
        default=None,
        help="Integrate a completed Showdown-Clicks report JSON into the canonical Gate 1 leaderboard",
    )
    parser.add_argument(
        "--leaderboard",
        type=str,
        default=None,
        help="Existing Gate 1 leaderboard JSON to update with --integrate-showdown-report (defaults to --output)",
    )
    parser.add_argument("--config", type=str, default="configs/phase1_eval.yaml", help="Phase 1 eval config path")
    args = parser.parse_args()

    if args.integrate_showdown_report is not None:
        if args.checkpoint or args.smoke or args.openvino_dir or args.osworld_server_url:
            parser.error(
                "--integrate-showdown-report cannot be combined with --checkpoint, --openvino-dir, --osworld-server-url, or --smoke"
            )
        res = integrate_showdown_report(
            report_path=args.integrate_showdown_report,
            leaderboard_path=args.leaderboard or args.output,
            output_path=args.output,
            config_path=args.config,
        )
    else:
        res = run_phase1_gate(
            output_path=args.output,
            showdown_limit=args.showdown_limit,
            screenspot_limit=args.screenspot_limit,
            osworld_tasks_limit=args.osworld_limit,
            smoke=args.smoke,
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            openvino_dir=args.openvino_dir,
            ov_device=args.ov_device,
            osworld_server_url=args.osworld_server_url,
        )
    print(f"PHASE1-GATE1: {'PASS' if res['gate1_passed'] else 'FAIL'} -> {args.output}")


if __name__ == "__main__":
    main()
