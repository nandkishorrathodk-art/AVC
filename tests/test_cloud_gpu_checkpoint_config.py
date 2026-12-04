import importlib.util
from pathlib import Path

import pytest


_RUNNER_PATH = Path(__file__).parents[1] / "kaggle" / "run_gate1_gate3_cloud_gpu.py"
_SPEC = importlib.util.spec_from_file_location("avcs_cloud_gpu_runner", _RUNNER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_RUNNER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_RUNNER)
_assert_trainable_pointer_restored = _RUNNER._assert_trainable_pointer_restored
_checkpoint_model_kwargs = _RUNNER._checkpoint_model_kwargs
_load_checkpoint_into_model = _RUNNER._load_checkpoint_into_model
_git_clone_with_retry = _RUNNER._git_clone_with_retry
_prepare_source_repo = _RUNNER._prepare_source_repo


def test_checkpoint_model_kwargs_restore_stage2_modules_and_fail_closed_pruner():
    kwargs = _checkpoint_model_kwargs(
        {
            "model_backend": "gui_actor_3b",
            "lora_config": {"lora_layers": 8, "r": 16, "lora_alpha": 32.0},
            "rolling_kv_enabled": True,
            "flow_drag_trained": True,
            "token_pruner_trained": False,
        }
    )

    assert kwargs["lora_layers"] == 8
    assert kwargs["lora_r"] == 16
    assert kwargs["enable_rolling_kv"] is True
    assert kwargs["enable_flow_drag"] is True
    assert kwargs["enable_token_pruning"] is False
    assert kwargs["train_token_pruner"] is False


def test_checkpoint_model_kwargs_reject_incompatible_backend():
    with pytest.raises(ValueError, match="GUI-Actor-3B"):
        _checkpoint_model_kwargs({"model_backend": "qwen_custom"})


def test_trainable_pointer_restore_requires_every_pointer_tensor():
    payload = {"pointer_frozen": False}
    expected = [
        "backbone.multi_patch_pointer_head.query_proj.weight",
        "backbone.multi_patch_pointer_head.key_proj.weight",
    ]

    _assert_trainable_pointer_restored(
        payload,
        {
            "module.backbone.multi_patch_pointer_head.query_proj.weight": object(),
            "module.backbone.multi_patch_pointer_head.key_proj.weight": object(),
        },
        expected,
    )

    with pytest.raises(RuntimeError, match="complete GUI-Actor pointer head"):
        _assert_trainable_pointer_restored(
            payload,
            {expected[0]: object()},
            expected,
        )


def test_frozen_pointer_checkpoint_does_not_require_adapter_pointer_keys():
    _assert_trainable_pointer_restored(
        {"pointer_frozen": True},
        {},
        ["backbone.multi_patch_pointer_head.query_proj.weight"],
    )


def test_checkpoint_loader_imports_repo_file_without_kaggle_package_namespace(tmp_path):
    repo = tmp_path / "repo"
    package_dir = repo / "kaggle"
    package_dir.mkdir(parents=True)
    (package_dir / "train_vla_gui_actor.py").write_text(
        "def load_checkpoint_into_model(model, checkpoint_path):\n"
        "    return {'model': model, 'checkpoint': str(checkpoint_path)}\n",
        encoding="utf-8",
    )
    marker_model = object()
    checkpoint = tmp_path / "checkpoint.pt"

    result = _load_checkpoint_into_model(str(repo), marker_model, checkpoint)

    assert result == {"model": marker_model, "checkpoint": str(checkpoint)}


def test_git_clone_retries_transient_worker_failure(monkeypatch, tmp_path):
    calls = []

    def flaky_run(command, *, check, env):
        calls.append((command, check, env.get("GIT_TERMINAL_PROMPT")))
        if len(calls) < 3:
            raise _RUNNER.subprocess.CalledProcessError(128, command)

    monkeypatch.setattr(_RUNNER.subprocess, "run", flaky_run)
    monkeypatch.setattr(_RUNNER.time, "sleep", lambda _seconds: None)

    destination = tmp_path / "repo-clone"
    _git_clone_with_retry("https://example.invalid/repo.git", str(destination), branch="main")

    assert len(calls) == 3
    assert calls[0][0][:5] == ["git", "clone", "--depth", "1", "-b"]
    assert all(call[1:] == (True, "0") for call in calls)


def test_source_repo_resolves_kaggle_preextracted_zip_layout(tmp_path):
    dataset_root = tmp_path / "dataset"
    source_root = dataset_root / "avcs_eval_source"
    for relative in (
        "avcs/models/gui_actor_singlepass.py",
        "avcs/eval/screenspot_pro.py",
        "kaggle/train_vla_gui_actor.py",
    ):
        path = source_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# source fixture\n", encoding="utf-8")

    assert _prepare_source_repo(dataset_root, tmp_path / "work") == source_root


def test_git_clone_uses_http_extraheader_without_mutating_url(monkeypatch, tmp_path):
    calls = []

    def ok_run(command, *, check, env):
        calls.append((command, check, env.get("GIT_TERMINAL_PROMPT")))

    monkeypatch.setattr(_RUNNER.subprocess, "run", ok_run)
    dest = tmp_path / "private-clone"
    _git_clone_with_retry(
        "https://github.com/nandkishorrathodk-art/AVCS-v1.git",
        str(dest),
        branch="forge-bounded-agency",
        token="dummy-test-token",
    )

    assert len(calls) == 1
    cmd = calls[0][0]
    assert cmd[0] == "git" and cmd[1] == "-c"
    assert cmd[2].startswith("http.https://github.com/.extraheader=AUTHORIZATION: basic ")
    assert "dummy-test-token" not in cmd[-2]
    assert cmd[-2] == "https://github.com/nandkishorrathodk-art/AVCS-v1.git"


def test_resolve_github_token_reads_env_when_kaggle_secrets_absent(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "dummy-env-token")
    assert _RUNNER._resolve_github_token() == "dummy-env-token"


def test_showdown_cache_dir_falls_back_from_readonly_cwd(monkeypatch, tmp_path):
    showdown_path = Path(__file__).parents[1] / "kaggle" / "eval_gui_actor_showdown.py"
    spec = importlib.util.spec_from_file_location("avcs_eval_showdown_ro", showdown_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    orig_mkdir = Path.mkdir

    def guarded_mkdir(self, mode=0o777, parents=False, exist_ok=False):
        if str(self).replace("\\", "/") == "data/showdown-clicks-dev":
            raise OSError(mod.errno.EROFS, "Read-only file system")
        return orig_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)

    monkeypatch.setattr(Path, "mkdir", guarded_mkdir)
    monkeypatch.setattr(mod.tempfile, "gettempdir", lambda: str(tmp_path))

    resolved = mod._ensure_writable_cache_dir("data/showdown-clicks-dev")
    assert resolved.is_dir()
    assert str(resolved).startswith(str(tmp_path)) or "/kaggle/working" in str(resolved).replace("\\", "/")


def test_cloud_gpu_runner_passes_writable_showdown_cache_dir():
    runner_src = _RUNNER_PATH.read_text(encoding="utf-8")
    assert '"--cache-dir",' in runner_src
    assert "/tmp/data_showdown_clicks_dev" in runner_src
    assert "/tmp/data_screenspot_pro" in runner_src
    assert "/kaggle/working/data_" not in runner_src


def test_cloud_gpu_runner_isolates_screenspot_only_subprocess(monkeypatch, tmp_path):
    captured = {}

    def fake_eval(**kwargs):
        captured.update(kwargs)
        return {"strict_accuracy": 0.0}

    monkeypatch.setattr(_RUNNER, "evaluate_screenspot_pro_cuda", fake_eval)
    monkeypatch.setattr(
        _RUNNER.sys,
        "argv",
        [
            "run_gate1_gate3_cloud_gpu.py",
            "--screenspot-only",
            "--repo",
            str(tmp_path / "repo"),
            "--checkpoint",
            str(tmp_path / "ckpt.pt"),
            "--out-dir",
            str(tmp_path / "out"),
            "--max-samples",
            "12",
            "--max-pixels",
            "501760",
        ],
    )

    _RUNNER._cli_main()

    assert captured["repo"] == str(tmp_path / "repo")
    assert captured["checkpoint_path"] == tmp_path / "ckpt.pt"
    assert captured["out_dir"] == tmp_path / "out"
    assert captured["max_samples"] == 12
    assert captured["max_pixels"] == 501760
