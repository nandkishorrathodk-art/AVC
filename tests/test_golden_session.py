import json
from pathlib import Path

import pytest

pytest.importorskip("tkinter")
from scripts import golden_session as app


def test_plan_only_accepts_task_pairs(tmp_path):
    plan = tmp_path / "plan.txt"
    row = '@("win11_142_notepad_test", "Type sky. Press Ctrl+Alt+X.")'
    plan.write_text(f"$tasks = @(\n{row}\n)")
    assert app.read_plan(plan) == [("win11_142_notepad_test", "Type sky.")]
    for bad in (row + "\n" + row, row + "\nInvoke-Expression $task", row.replace("142", "../142")):
        plan.write_text(bad)
        with pytest.raises(ValueError):
            app.read_plan(plan)


@pytest.mark.parametrize("actions,sync,ok", [
    ([3, 8, 9], 1.0, False), ([0, 9], 5.0, False), ([7, 9], 2.6, True),
])
def test_golden_take_requires_interaction_and_sync(tmp_path, actions, sync, ok):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    folder = tmp_path / "review"
    data = folder / "data"
    data.mkdir(parents=True)
    (folder / "meta").mkdir()
    shard = data / "file.parquet"
    pq.write_table(pa.table({"action_kind": actions}), shard)
    manifest = {
        "capture_backend": "wgc", "cleaned_step_count": len(actions),
        "qa_report": {"p95_sync_error_ms": sync, "sync_within_5ms": True, "pass_rate": 1.0},
        "shard_info": {"shards": [str(shard)], "videos": []},
    }
    meta = Path("meta/recording_manifest.json")
    (folder / meta).write_text(json.dumps(manifest))
    assert app.inspect_take(folder)[0] is ok
    dest = tmp_path / "recordings"
    dest.mkdir()
    with pytest.raises(FileExistsError):
        app.keep_take(folder, dest)
    assert shard.is_file()
    if ok:
        target = dest / "win11_142_notepad_test"
        app.keep_take(folder, target)
        saved = json.loads((target / meta).read_text())
        assert saved["operator_confirmed_human_completion"] is True
        assert Path(saved["shard_info"]["shards"][0]).is_file()
