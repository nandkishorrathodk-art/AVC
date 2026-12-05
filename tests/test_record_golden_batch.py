from __future__ import annotations

import subprocess
import json
from pathlib import Path

import pytest

from scripts import record_golden_batch as rgb


def test_sprint_schedule_has_500_unique_tasks_covering_all_10_primitives() -> None:
    tasks = rgb.build_sprint_tasks()
    assert len(tasks) == 500
    assert len({t.shard_name for t in tasks}) == 500

    day1 = rgb.get_day_tasks(1)
    assert len(day1) == 100
    assert {t.category for t in day1} == {
        "explorer", "browser", "editor", "settings", "calculator", "cross_app"
    }
    day1_primitives = {p for t in day1 for p in t.focus_primitives}
    for required in ("left_click", "right_click", "double_click", "mouse_move", "drag_start", "scroll", "hotkey", "type_text", "wait", "stop"):
        assert required in day1_primitives


def test_run_batch_invokes_native_recorder_audits_and_exports(tmp_path: Path) -> None:
    commands: list[list[str]] = []

    def fake_run(cmd, check=False, cwd=None):
        commands.append(list(cmd))
        if "--record" in cmd:
            out_idx = cmd.index("--output") + 1
            out_dir = Path(cmd[out_idx])
            data_dir = out_dir / "data" / "chunk-000"
            data_dir.mkdir(parents=True, exist_ok=True)
            (data_dir / "file-000.parquet").touch()
            meta = out_dir / "meta"
            meta.mkdir(parents=True, exist_ok=True)
            (meta / "recording_manifest.json").write_text(json.dumps({
                "episode_id": out_dir.name,
                "cleaned_step_count": 3,
            }))
        return subprocess.CompletedProcess(cmd, returncode=0)

    def fake_audit(path, min_primitive_count=10):
        path = Path(path)
        n = len(list(path.glob("golden_d*"))) if path.name == "recordings" else 1
        episode_rows = [
            {
                "passed": True,
                "cpu_metric_reliable": True,
                "cpu_within_budget": True,
            }
            for _ in range(n)
        ]
        return {
            "total_episodes": n,
            "passing_episodes": n,
            "episodes": episode_rows,
            "cpu_audit": {"within_budget": True},
            "corrupted_or_unreadable_shards": [],
            "duplicate_episode_ids": [],
        }

    answers = iter(["", ""])
    summary = rgb.run_batch(
        day=1,
        start=1,
        count=2,
        duration=20.0,
        fps=240.0,
        corpus_root=tmp_path / "recordings",
        export_dest=tmp_path / "golden_verified",
        audit_every=2,
        auto_export=True,
        minimize_terminal=True,
        python_exe="python",
        runner=fake_run,
        auditor=fake_audit,
        input_fn=lambda _prompt: next(answers),
    )

    assert summary == {
        "day": 1,
        "attempted": 2,
        "recorded_ok": 2,
        "passed": 2,
        "failed": 0,
        "skipped": 0,
        "stopped": False,
        "corpus_episodes": 2,
        "corpus_qa_passed": 2,
        "corpus_cpu_within_budget": True,
    }
    assert len(commands) == 3  # 2 records + 1 export; audits run directly
    assert "--record" in commands[0]
    assert "--minimize-terminal" in commands[0]
    assert "--fps" in commands[0] and "240.0" in commands[0]
    assert "--export-passing-corpus" in commands[2]
    assert "--overwrite" not in commands[2]


def test_recorder_exit_zero_does_not_count_as_qa_pass(tmp_path: Path) -> None:
    def fake_run(cmd, check=False, cwd=None):
        out_dir = Path(cmd[cmd.index("--output") + 1])
        (out_dir / "data").mkdir(parents=True, exist_ok=True)
        return subprocess.CompletedProcess(cmd, returncode=0)

    def failing_audit(_path, min_primitive_count=10):
        return {
            "total_episodes": 1,
            "passing_episodes": 0,
            "episodes": [{"passed": False}],
            "cpu_audit": {"within_budget": False},
            "corrupted_or_unreadable_shards": [],
            "duplicate_episode_ids": [],
        }

    summary = rgb.run_batch(
        day=1,
        count=1,
        corpus_root=tmp_path / "recordings",
        auto_export=False,
        audit_every=0,
        runner=fake_run,
        auditor=failing_audit,
        input_fn=lambda _prompt: "",
    )
    assert summary["recorded_ok"] == 1
    assert summary["passed"] == 0
    assert summary["failed"] == 1


def test_incomplete_existing_shard_is_never_resumed_or_overwritten(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    partial = root / rgb.get_day_tasks(1)[0].shard_name / "data"
    partial.mkdir(parents=True)
    with pytest.raises(FileExistsError, match="incomplete"):
        rgb.run_batch(
            day=1,
            count=1,
            corpus_root=root,
            auto_export=False,
            input_fn=lambda _prompt: "",
            auditor=lambda *_args, **_kwargs: {},
        )


def test_get_day_tasks_rejects_invalid_day() -> None:
    with pytest.raises(ValueError, match="between 1 and 5"):
        rgb.get_day_tasks(6)
