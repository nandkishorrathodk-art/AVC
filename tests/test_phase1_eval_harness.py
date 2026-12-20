"""Contract and functional tests for Phase 1 Evaluation Harness and Gate 1."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from avcs.eval import (
    OSWorldObservationContract,
    bootstrap_confidence_interval,
    generate_osworld_smoke_tasks,
    generate_synthetic_screenspot_pro_suite,
    generate_synthetic_showdown_suite,
    load_showdown_clicks_dev,
    run_benchmark,
    run_osworld_eval,
    run_phase1_gate,
    run_screenspot_pro,
    verify_mock_agent_lifecycle,
    verify_protocol_roundtrip,
)
from avcs.models import LocalVAMClient
from avcs.runtime.agent import AceAgent
from avcs.eval.phase1_gate import _FastVLAClientAdapter, integrate_showdown_report, main as phase1_gate_main
import importlib.util

_showdown_eval_spec = importlib.util.spec_from_file_location(
    "avcs_showdown_eval", Path("kaggle/eval_gui_actor_showdown.py")
)
assert _showdown_eval_spec and _showdown_eval_spec.loader
_showdown_eval_module = importlib.util.module_from_spec(_showdown_eval_spec)
_showdown_eval_spec.loader.exec_module(_showdown_eval_module)
_nearest_rank_percentile = _showdown_eval_module._nearest_rank_percentile


def test_showdown_strategy_selection_remains_diagnostic_not_primary():
    # Even if another decode strategy wins on the evaluated rows, the declared
    # primary metric stays fixed and a development run cannot satisfy the gate.
    selected, score = _showdown_eval_module._primary_pointer_metric(
        "subpixel_argmax", subpixel=41.0, sharpened=89.0, soft=55.0
    )
    assert selected == "subpixel_argmax"
    assert score == 41.0
    assert _showdown_eval_module._gate_eligible("development", True) is False
    assert _showdown_eval_module._gate_eligible("locked_test", False) is False
    assert _showdown_eval_module._gate_eligible("locked_test", True) is True


def test_showdown_latency_percentiles_use_nearest_rank_and_validate_values():
    assert _nearest_rank_percentile([9, 1, 5, 3, 7], 0.50) == 5.0
    assert _nearest_rank_percentile([9, 1, 5, 3, 7], 0.95) == 9.0
    assert _nearest_rank_percentile([], 0.95) == 0.0
    with pytest.raises(ValueError, match="percentile"):
        _nearest_rank_percentile([1.0], 0.0)
    with pytest.raises(ValueError, match="finite and non-negative"):
        _nearest_rank_percentile([1.0, float("nan")], 0.95)


def test_fast_vla_checkpoint_adapter_forwards_rgb_and_canvas_contract():
    class FakeEngine:
        def __init__(self):
            self.kwargs = None

        def act(self, **kwargs):
            self.kwargs = kwargs
            return {"action": "left_click", "coordinate": [12, 34], "authorized": True}

    engine = FakeEngine()
    frame = Image.new("RGB", (1280, 800))
    result = _FastVLAClientAdapter(engine).act(
        frame=frame,
        instruction="click the target",
        width=1280,
        height=800,
        session_id="ignored-by-single-sample-eval",
    )

    assert result["coordinate"] == [12, 34]
    assert engine.kwargs == {
        "image": frame,
        "instruction": "click the target",
        "canvas_w": 1280,
        "canvas_h": 800,
    }


def _offline_agent() -> AceAgent:
    return AceAgent(
        client=LocalVAMClient(
            endpoint="http://127.0.0.1:0/v1",
            model="test-offline-mock",
            allow_offline_mock=True,
        )  # type: ignore[arg-type]
    )


def test_phase1_configs_exist_and_parse():
    cfg_eval = Path("configs/phase1_eval.yaml")
    cfg_model = Path("configs/model_pure_rgb_vla.yaml")
    assert cfg_eval.exists()
    assert cfg_model.exists()
    text = cfg_eval.read_text(encoding="utf-8")
    assert 'mode: "pure_rgb"' in text
    assert "use_a11y_tree: false" in text


def test_protocol_deterministic_roundtrip_all_10_primitives():
    res = verify_protocol_roundtrip()
    assert res["passed"] is True
    assert res["primitives_verified"] == 10


def test_mock_agent_lifecycle_start_plan_reset_close():
    res = verify_mock_agent_lifecycle()
    assert res["passed"] is True
    assert res["errors"] == 0
    assert res["closed_guard_verified"] is True


def test_showdown_bootstrap_ci_and_csv_loader(tmp_path: Path):
    low, high = bootstrap_confidence_interval([True] * 8 + [False] * 2, n_resamples=400, seed=7)
    assert 0.4 <= low <= 0.8 <= high <= 1.0

    # Create a tiny synthetic showdown CSV + JPEG
    img_path = tmp_path / "shot.jpg"
    Image.new("RGB", (1920, 1080), color=(30, 40, 50)).save(img_path, format="JPEG")
    csv_path = tmp_path / "data.csv"
    csv_path.write_text(
        "id,instruction,x1,y1,x2,y2,width,height,image\n"
        "row1,Click Submit,960,540,1056,594,1920,1080,shot.jpg\n",
        encoding="utf-8",
    )

    samples = load_showdown_clicks_dev(str(csv_path))
    assert len(samples) == 1
    assert samples[0].target_bbox == (640, 400, 704, 440)  # Scaled to 1280x800
    assert samples[0].image_bytes is not None

    agent = _offline_agent()
    report = run_benchmark(agent=agent, samples=generate_synthetic_showdown_suite(count=10), tolerance_px=15.0)
    assert "bootstrap_95_ci" in report
    assert "strict_accuracy" in report
    assert "latency_p95_ms" in report
    assert report["sample_count"] == 10


def test_screenspot_pro_smoke_and_small_icon_recall():
    agent = _offline_agent()
    samples = generate_synthetic_screenspot_pro_suite(count=12)
    report = run_screenspot_pro(agent=agent, samples=samples, tolerance_px=15.0)
    assert report["observation_mode"] == "pure_rgb"
    assert report["sample_count"] == 12
    assert report["small_icon_count"] >= 8
    assert "small_icon_recall" in report
    assert "bootstrap_95_ci" in report
    assert "latency_p95_ms" in report


def test_osworld_pure_rgb_contract_and_30_task_smoke(tmp_path: Path):
    with pytest.raises(ValueError, match="forbidden"):
        OSWorldObservationContract(observation_mode="pure_rgb", use_a11y_tree=True)
    with pytest.raises(ValueError, match="pure_rgb"):
        OSWorldObservationContract(observation_mode="a11y_tree")

    agent = _offline_agent()
    tasks = generate_osworld_smoke_tasks(count=30)
    log_path = tmp_path / "osworld_rollouts.jsonl"
    report = run_osworld_eval(agent=agent, tasks=tasks, rollout_log_path=str(log_path))

    assert report["task_count"] == 30
    assert report["observation_mode"] == "pure_rgb"
    assert report["env_flags"]["require_a11y_tree"] is False
    assert report["deterministic_reset_rate"] == 100.0
    assert report["error_count"] == 0
    assert log_path.exists()
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 30


def test_phase1_gate_runner_outputs_leaderboard(tmp_path: Path):
    out_file = tmp_path / "leaderboard.json"
    leaderboard = run_phase1_gate(output_path=str(out_file), smoke=True)
    assert leaderboard["gate1_passed"] is False
    assert leaderboard["harness_smoke_passed"] is True
    assert leaderboard["smoke"] is True
    assert leaderboard["evaluation_model"]["mode"] == "offline_mock"
    assert leaderboard["evaluation_model"]["trained_vla_checkpoint_loaded"] is False
    assert "CI smoke mode does not satisfy the full Phase 1 benchmark gate" in leaderboard["gate1_blockers"]
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["checks"]["protocol_roundtrip"]["primitives_verified"] == 10
    assert loaded["measured_local"]["osworld_verified_smoke"]["task_count"] == 30
    assert len(loaded["published_literature_baselines"]) >= 5


def test_full_gate_refuses_missing_real_benchmark_assets(tmp_path: Path):
    config = tmp_path / "missing_assets.yaml"
    config.write_text(
        "benchmarks:\n"
        "  showdown_clicks:\n"
        f"    data_path: '{tmp_path / 'missing.csv'}'\n"
        "  screenspot_pro:\n"
        f"    data_dir: '{tmp_path / 'missing_screenspot'}'\n"
        "  osworld_verified:\n"
        f"    manifest_dir: '{tmp_path / 'missing_osworld'}'\n",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="genuine benchmark assets"):
        run_phase1_gate(config_path=str(config), smoke=False, output_path=str(tmp_path / "out.json"))


def _make_showdown_557_report(
    *,
    total_samples: int = 557,
    primary_hits: int = 283,
    secondary_hits: int = 344,
    latency_p95_ms: float = 17104.2,
    checkpoint_sha256: str = "857d3816c1c598d97b37300304198873e4c1f9d9893b23704462b66b72694b66",
    evaluation_type: str = "trained_checkpoint",
    include_results: bool = False,
) -> dict:
    strict_pct = round((primary_hits / total_samples) * 100.0, 2)
    sec_pct = round((secondary_hits / total_samples) * 100.0, 2)
    report = {
        "model": "AVCS-Step4-8epoch-diagnostic",
        "benchmark": "generalagents/showdown-clicks-dev",
        "evaluation_type": evaluation_type,
        "checkpoint_path": "runs/checkpoints/gui_actor_step6_2_best.pt",
        "checkpoint_sha256": checkpoint_sha256,
        "runtime_metadata": {
            "backend": "openvino_3b",
            "engine_device": "cpu",
            "requested_openvino_device": "GPU",
            "checkpoint_loaded": True,
            "compiled_devices": {
                "embed_tokens.xml": "GPU",
                "visual.xml": "GPU",
                "language_model.xml": "GPU",
            },
            "model_backend": "openvino_3b",
            "ov_device": "GPU",
            "precision": "fp32",
        },
        "total_samples": total_samples,
        "primary_metric": "strict_0px_in_bbox",
        "primary_hits": primary_hits,
        "primary_accuracy_percent": strict_pct,
        "primary_wilson_95_ci": [46.66, 54.94],
        "primary_bootstrap_95_ci": [46.86, 55.12],
        "secondary_metric": "diagnostic_15px_edge_distance",
        "secondary_hits_15px": secondary_hits,
        "secondary_accuracy_15px_percent": sec_pct,
        "secondary_wilson_95_ci_15px": [57.66, 65.7],
        "secondary_bootstrap_95_ci_15px": [57.63, 66.07],
        "latency_p50_ms": 13080.5,
        "latency_p90_ms": 14874.0,
        "latency_p95_ms": latency_p95_ms,
        "latency_p99_ms": 31363.8,
        "latency_mean_ms": 17404.3,
    }
    if include_results:
        report["results"] = [
            {
                "sample_id": f"s_{i}",
                "hit_strict": i < primary_hits,
                "hit_at_15px": i < secondary_hits,
            }
            for i in range(total_samples)
        ]
    return report


def test_integrate_showdown_report_preserves_mock_and_fails_closed(tmp_path: Path):
    lb_path = tmp_path / "phase1_gate1_leaderboard.json"
    # Seed historical offline_mock leaderboard via run_phase1_gate smoke
    prev = run_phase1_gate(output_path=str(lb_path), smoke=True)
    assert prev["evaluation_model"]["mode"] == "offline_mock"
    prev_mock_showdown = dict(prev["measured_local"]["showdown_clicks"])

    report_path = tmp_path / "showdown_557.json"
    report_path.write_text(
        json.dumps(_make_showdown_557_report(include_results=True)),
        encoding="utf-8",
    )

    updated = integrate_showdown_report(
        report_path=str(report_path),
        leaderboard_path=str(lb_path),
    )

    assert updated["gate1_passed"] is False
    assert updated["accuracy_gate_passed"] is False
    assert updated["latency_gate_passed"] is False
    assert updated["harness_smoke_passed"] is True
    assert updated["evaluation_model"]["trained_vla_checkpoint_loaded"] is True
    assert updated["evaluation_model"]["checkpoint_sha256"] == (
        "857d3816c1c598d97b37300304198873e4c1f9d9893b23704462b66b72694b66"
    )
    assert updated["evaluation_model"]["backend"] == "openvino_3b"
    assert updated["evaluation_model"]["openvino_device"] == "GPU"
    assert updated["evaluation_model"]["compiled_devices"] == {
        "embed_tokens.xml": "GPU",
        "visual.xml": "GPU",
        "language_model.xml": "GPU",
    }

    sd = updated["measured_local"]["showdown_clicks"]
    assert sd["sample_count"] == 557
    assert sd["strict_hits"] == 283
    assert sd["strict_accuracy"] == 50.81
    assert sd["hits"] == 344
    assert sd["accuracy"] == 61.76
    assert sd["strict_wilson_95_ci"] == [46.66, 54.94]
    assert sd["strict_bootstrap_95_ci"] == [46.86, 55.12]
    assert sd["wilson_95_ci"] == [57.66, 65.7]
    assert sd["bootstrap_95_ci"] == [57.63, 66.07]
    assert sd["latency_p50_ms"] == 13080.5
    assert sd["latency_p90_ms"] == 14874.0
    assert sd["latency_p95_ms"] == 17104.2
    assert sd["latency_p99_ms"] == 31363.8
    assert sd["latency_mean_ms"] == 17404.3
    assert "results" not in sd
    assert "results" not in updated["measured_local"]["trained_checkpoint_runs"]["AVCS-Step4-8epoch-diagnostic"]

    # Historical offline_mock metrics must remain preserved verbatim and non-checkpoint sections labeled
    hist = updated["historical_offline_mock_diagnostics"]
    assert hist["evaluation_model"]["mode"] == "offline_mock"
    assert hist["showdown_clicks"] == prev_mock_showdown
    assert updated["measured_local"]["screenspot_pro"]["evaluation_mode"] == "offline_mock"
    assert updated["measured_local"]["osworld_verified_smoke"]["evaluation_mode"] == "offline_mock"

    blockers_joined = " | ".join(updated["gate1_blockers"])
    assert "ScreenSpot-Pro" in blockers_joined
    assert "OSWorld-Verified" in blockers_joined
    assert "50.81%" in blockers_joined
    assert "17104.2 ms" in blockers_joined

    # Idempotency check: re-integrating must not overwrite historical_offline_mock_diagnostics
    updated_2 = integrate_showdown_report(
        report_path=str(report_path),
        leaderboard_path=str(lb_path),
    )
    assert updated_2["historical_offline_mock_diagnostics"] == hist


def test_integrate_showdown_report_stays_fail_closed_even_if_accuracy_and_latency_pass(tmp_path: Path):
    lb_path = tmp_path / "lb.json"
    run_phase1_gate(output_path=str(lb_path), smoke=True)

    report_path = tmp_path / "showdown_fast_accurate.json"
    report_path.write_text(
        json.dumps(
            _make_showdown_557_report(
                primary_hits=420,
                secondary_hits=470,
                latency_p95_ms=220.0,
            )
        ),
        encoding="utf-8",
    )

    updated = integrate_showdown_report(
        report_path=str(report_path),
        leaderboard_path=str(lb_path),
    )
    assert updated["accuracy_gate_passed"] is True
    assert updated["latency_gate_passed"] is True
    assert updated["gate1_passed"] is False
    assert any("ScreenSpot-Pro" in b for b in updated["gate1_blockers"])
    assert any("OSWorld-Verified" in b for b in updated["gate1_blockers"])


def test_integrate_showdown_report_fails_closed_on_missing_sha_sub_557_or_missing_leaderboard(tmp_path: Path):
    report_path = tmp_path / "bad_sha_sub_557.json"
    report_path.write_text(
        json.dumps(
            _make_showdown_557_report(
                total_samples=20,
                primary_hits=15,
                secondary_hits=18,
                latency_p95_ms=120.0,
                checkpoint_sha256="not-a-valid-sha",
            )
        ),
        encoding="utf-8",
    )

    out_path = tmp_path / "new_lb.json"
    res = integrate_showdown_report(
        report_path=str(report_path),
        leaderboard_path=str(out_path),
    )
    assert res["gate1_passed"] is False
    assert res["evaluation_model"]["trained_vla_checkpoint_loaded"] is False
    blockers = " | ".join(res["gate1_blockers"])
    assert "SHA-256" in blockers
    assert "20/557" in blockers
    assert "ScreenSpot-Pro" in blockers
    assert "OSWorld-Verified" in blockers


def test_integrate_showdown_report_rejects_inconsistent_or_corrupt_reports(tmp_path: Path):
    lb_path = tmp_path / "lb.json"

    bad_acc = _make_showdown_557_report(primary_hits=100)
    bad_acc["primary_accuracy_percent"] = 95.0
    p_acc = tmp_path / "bad_acc.json"
    p_acc.write_text(json.dumps(bad_acc), encoding="utf-8")
    with pytest.raises(ValueError, match="strict accuracy mismatch"):
        integrate_showdown_report(str(p_acc), leaderboard_path=str(lb_path))

    bad_results = _make_showdown_557_report(total_samples=10, primary_hits=5, secondary_hits=7, include_results=True)
    bad_results["results"][0]["hit_strict"] = False  # now only 4 strict hits vs summary=5
    p_res = tmp_path / "bad_results.json"
    p_res.write_text(json.dumps(bad_results), encoding="utf-8")
    with pytest.raises(ValueError, match="strict hits mismatch"):
        integrate_showdown_report(str(p_res), leaderboard_path=str(lb_path))

    with pytest.raises(FileNotFoundError):
        integrate_showdown_report(str(tmp_path / "missing.json"), leaderboard_path=str(lb_path))

    # Tolerant 15px hits cannot be fewer than strict 0px hits
    bad_mono = _make_showdown_557_report(total_samples=10, primary_hits=8, secondary_hits=3)
    p_mono = tmp_path / "bad_mono.json"
    p_mono.write_text(json.dumps(bad_mono), encoding="utf-8")
    with pytest.raises(ValueError, match="hit count contradiction"):
        integrate_showdown_report(str(p_mono), leaderboard_path=str(lb_path))

    # Non-dict entry inside results must not bypass per-sample validation
    bad_entry = _make_showdown_557_report(total_samples=2, primary_hits=2, secondary_hits=2)
    bad_entry["results"] = [{"hit_strict": False}, "corrupt"]
    p_entry = tmp_path / "bad_entry.json"
    p_entry.write_text(json.dumps(bad_entry), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON objects"):
        integrate_showdown_report(str(p_entry), leaderboard_path=str(lb_path))

    # Non-boolean hit_strict (e.g., string "false") must be rejected
    bad_bool = _make_showdown_557_report(total_samples=2, primary_hits=1, secondary_hits=1, include_results=True)
    bad_bool["results"][0]["hit_strict"] = "false"
    p_bool = tmp_path / "bad_bool.json"
    p_bool.write_text(json.dumps(bad_bool), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a boolean"):
        integrate_showdown_report(str(p_bool), leaderboard_path=str(lb_path))

    # Per-sample contradiction: hit_strict=True with hit_at_15px=False
    bad_sample_pair = _make_showdown_557_report(total_samples=2, primary_hits=1, secondary_hits=1, include_results=True)
    bad_sample_pair["results"][0]["hit_at_15px"] = False
    bad_sample_pair["results"][1]["hit_at_15px"] = True
    p_pair = tmp_path / "bad_pair.json"
    p_pair.write_text(json.dumps(bad_sample_pair), encoding="utf-8")
    with pytest.raises(ValueError, match="hit_strict=True"):
        integrate_showdown_report(str(p_pair), leaderboard_path=str(lb_path))

    # Inverted CI, negative tolerance_px, out-of-order latency percentiles, and NaN constants
    bad_ci = _make_showdown_557_report()
    bad_ci["primary_wilson_95_ci"] = [90.0, 10.0]
    p_ci = tmp_path / "bad_ci.json"
    p_ci.write_text(json.dumps(bad_ci), encoding="utf-8")
    with pytest.raises(ValueError, match="Inverted confidence interval"):
        integrate_showdown_report(str(p_ci), leaderboard_path=str(lb_path))

    bad_tol = _make_showdown_557_report()
    bad_tol["tolerance_px"] = -5.0
    p_tol = tmp_path / "bad_tol.json"
    p_tol.write_text(json.dumps(bad_tol), encoding="utf-8")
    with pytest.raises(ValueError, match="tolerance_px"):
        integrate_showdown_report(str(p_tol), leaderboard_path=str(lb_path))

    bad_lat = _make_showdown_557_report()
    bad_lat["latency_p95_ms"] = -10.0
    p_lat = tmp_path / "bad_lat.json"
    p_lat.write_text(json.dumps(bad_lat), encoding="utf-8")
    with pytest.raises(ValueError, match="latency_p95_ms"):
        integrate_showdown_report(str(p_lat), leaderboard_path=str(lb_path))

    p_nan = tmp_path / "bad_nan.json"
    p_nan.write_text(json.dumps(_make_showdown_557_report()).replace("13080.5", "NaN"), encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite|JSON constant"):
        integrate_showdown_report(str(p_nan), leaderboard_path=str(lb_path))


def test_integrate_showdown_report_schema_b_and_pure_rgb_contract_violation(tmp_path: Path):
    # Schema B output produced directly by avcs.eval.showdown.run_benchmark(...)
    agent = _offline_agent()
    sb_report = run_benchmark(agent=agent, samples=generate_synthetic_showdown_suite(count=5), tolerance_px=15.0)
    sb_path = tmp_path / "schema_b.json"
    sb_path.write_text(json.dumps(sb_report), encoding="utf-8")

    lb_path = tmp_path / "lb.json"
    seed = run_phase1_gate(output_path=str(lb_path), smoke=True)
    # Tamper prior leaderboard to simulate a pure-RGB contract violation (use_dom=True) and local_server_runs
    seed["observation_contract"]["use_dom"] = True
    seed["measured_local"]["local_server_runs"] = {"srv": {"strict_accuracy": 10.0}}
    lb_path.write_text(json.dumps(seed), encoding="utf-8")

    integrated = integrate_showdown_report(
        report_path=str(sb_path),
        leaderboard_path=str(lb_path),
        dataset_source="cleanroom_synthetic",
    )
    assert integrated["gate1_passed"] is False
    assert integrated["harness_smoke_passed"] is False
    sd = integrated["measured_local"]["showdown_clicks"]
    assert sd["sample_count"] == 5
    assert "results" not in sd
    assert isinstance(sd["strict_wilson_95_ci"], list) and len(sd["strict_wilson_95_ci"]) == 2
    assert integrated["measured_local"]["local_server_runs"] == {"srv": {"strict_accuracy": 10.0}}
    blockers = " | ".join(integrated["gate1_blockers"])
    assert "Pure-RGB observation contract violation" in blockers
    assert "not 'trained_checkpoint'" in blockers


def test_phase1_gate_cli_integrate_showdown_report_and_canonical_leaderboard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    seed_lb = tmp_path / "seed_lb.json"
    run_phase1_gate(output_path=str(seed_lb), smoke=True)
    out_lb = tmp_path / "out_lb.json"
    report_path = tmp_path / "sd_557.json"
    report_path.write_text(json.dumps(_make_showdown_557_report()), encoding="utf-8")

    monkeypatch.setattr(
        "sys.argv",
        [
            "avcs.eval.phase1_gate",
            "--integrate-showdown-report",
            str(report_path),
            "--leaderboard",
            str(seed_lb),
            "--output",
            str(out_lb),
        ],
    )
    phase1_gate_main()
    captured = capsys.readouterr().out
    assert "PHASE1-GATE1: FAIL" in captured
    assert out_lb.is_file()
    written = json.loads(out_lb.read_text(encoding="utf-8"))
    assert written["measured_local"]["showdown_clicks"]["sample_count"] == 557
    assert "historical_offline_mock_diagnostics" in written

    # Mutually exclusive CLI guards
    for extra_args in (["--smoke"], ["--openvino-dir", "ov_dir"]):
        monkeypatch.setattr(
            "sys.argv",
            ["avcs.eval.phase1_gate", "--integrate-showdown-report", str(report_path), *extra_args],
        )
        with pytest.raises(SystemExit):
            phase1_gate_main()

    # Empty --integrate-showdown-report path must fail closed rather than falling back to run_phase1_gate
    monkeypatch.setattr("sys.argv", ["avcs.eval.phase1_gate", "--integrate-showdown-report", ""])
    with pytest.raises(FileNotFoundError):
        phase1_gate_main()

    # Verify committed canonical leaderboard artifact reflects Showdown-557 fail-closed state
    canonical_lb = Path("benchmarks/results/phase1_gate1_leaderboard.json")
    assert canonical_lb.is_file()
    canonical = json.loads(canonical_lb.read_text(encoding="utf-8"))
    assert canonical["gate1_passed"] is False
    assert canonical["accuracy_gate_passed"] is False
    assert canonical["latency_gate_passed"] is False
    assert canonical["evaluation_model"]["checkpoint_sha256"] == (
        "857d3816c1c598d97b37300304198873e4c1f9d9893b23704462b66b72694b66"
    )
    assert canonical["measured_local"]["showdown_clicks"]["strict_hits"] == 283
    assert canonical["measured_local"]["showdown_clicks"]["sample_count"] == 557
    assert canonical["historical_offline_mock_diagnostics"]["evaluation_model"]["mode"] == "offline_mock"


def test_load_screenspot_pro_fiftyone_format(tmp_path: Path) -> None:
    from PIL import Image
    from avcs.eval.screenspot_pro import load_screenspot_pro

    data_dir = tmp_path / "ss_pro"
    (data_dir / "data").mkdir(parents=True)
    img_path = data_dir / "data" / "shot_01.png"
    Image.new("RGB", (2000, 1000), color=(30, 35, 45)).save(img_path, format="PNG")

    payload = {
        "samples": [
            {
                "filepath": "data/shot_01.png",
                "ui_id": "word_macos_0",
                "instruction": "create a new list",
                "application": {"_cls": "Classification", "label": "word"},
                "group": {"_cls": "Classification", "label": "Office"},
                "action_detection": {
                    "_cls": "Detection",
                    "bounding_box": [0.25, 0.20, 0.01, 0.02],
                },
                "metadata": {"width": 2000, "height": 1000},
            }
        ]
    }
    (data_dir / "samples.json").write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_screenspot_pro(str(data_dir))
    assert len(loaded) == 1
    s = loaded[0]
    assert s.id == "word_macos_0"
    assert s.app_category == "word"
    assert s.screen_size == (2000, 1000)
    assert s.target_bbox == (500, 200, 520, 220)
    assert s.is_small_icon is True
    assert s.image_bytes is not None and len(s.image_bytes) > 0
