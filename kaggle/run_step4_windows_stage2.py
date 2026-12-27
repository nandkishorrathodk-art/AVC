"""Kaggle Step 4 Windows Stage 2 runner (token pruning remains OFF):

1. Discovers verified Windows 11 demos (`demo_10..demo_99`, never unaudited `demo_01..09`)
   mounted from `nandkishorrathod/avcs-windows-clean-demos` under `/kaggle/input/`.
2. Defaults to LoRA on the top 8 decoder blocks and a trainable `multi_patch_pointer_head`;
   the legacy fully frozen mode requires explicit environment configuration.
3. Trains Stage 2 modules (pooled temporal summary memory, legacy `RollingKVMemory` name + `temporal_residual_head` +
   `prev_action_embed` + `cursor_proj` + `query_proj` + `ParallelActionHeads` +
   `FlowMatchingDragExpert`) on chronological sequential `lerobot_v3` Windows
   episodes (`--enable-rolling-kv`, `--enable-scroll`, `--enable-flow-drag`,
   `--enable-key-payload`) with ShowUI token pruning OFF so pointer & Windows
   bbox recovery isolate cleanly.
4. Evaluates every sequential native-aspect Windows validation step with
   `overfit_check` (`--all-samples --steps 0`) and runs a 100-sample
   `showdown-clicks-dev` parity check (`1,003,520` px), then packages
   `/kaggle/working/avcs_step4_windows_stage2_results.zip`.
"""
from __future__ import annotations

import os
import json
import base64
import re
import shutil
import subprocess
import sys
import zipfile


def run_live(cmd: list[str], log_path: str, env: dict[str, str]) -> int:
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            lf.write(line)
        return proc.wait()


def _resolve_github_token() -> str | None:
    """Resolve private-repository read access from Kaggle Secrets or the environment."""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        value = UserSecretsClient().get_secret("GITHUB_TOKEN")
        if isinstance(value, str) and value.strip():
            return value.strip()
    except Exception:
        pass
    value = os.environ.get("GITHUB_TOKEN", "").strip()
    return value or None


def _git_env(repo_url: str, base_env: dict[str, str]) -> dict[str, str]:
    """Pass GitHub auth through git config environment without printing or persisting it."""
    env = base_env.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    token = _resolve_github_token() if "github.com" in repo_url else None
    if token:
        basic = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
        env["GIT_CONFIG_COUNT"] = "1"
        env["GIT_CONFIG_KEY_0"] = "http.https://github.com/.extraheader"
        env["GIT_CONFIG_VALUE_0"] = f"AUTHORIZATION: basic {basic}"
    return env


def find_verified_demo_dirs(input_root: str = "/kaggle/input") -> list[str]:
    """Discovers verified Windows demo_10..99 directories (excluding unaudited demo_01..09)."""
    repo_candidate = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if os.path.isdir(os.path.join(repo_candidate, "avcs")) and repo_candidate not in sys.path:
        sys.path.insert(0, repo_candidate)
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    from avcs.data.lerobot_v3 import discover_verified_demo_dirs

    return discover_verified_demo_dirs(input_root=input_root)


def find_verified_corpus_dirs(
    input_root: str = "/kaggle/input",
    env: dict[str, str] | None = None,
) -> list[str]:
    """Find verified Windows demos (`demo_10..99`) or a multi-episode LeRobot v3 corpus dir."""
    source = os.environ if env is None else env
    explicit = (source.get("AVCS_STEP4_CORPUS_DIR") or "").strip()
    if explicit:
        if not os.path.isdir(os.path.join(explicit, "data")):
            raise RuntimeError(f"AVCS_STEP4_CORPUS_DIR has no data/ directory: {explicit}")
        return [explicit]

    demo_dirs = find_verified_demo_dirs(input_root=input_root)
    if demo_dirs:
        return demo_dirs

    if not os.path.isdir(input_root):
        return []

    corpus_dirs: list[str] = []
    for cur_root, dirnames, filenames in os.walk(input_root):
        dirnames.sort()
        if "data" in dirnames and "manifest.json" in filenames:
            manifest_path = os.path.join(cur_root, "manifest.json")
            try:
                with open(manifest_path, "r", encoding="utf-8") as mf:
                    manifest = json.load(mf)
            except (OSError, json.JSONDecodeError):
                manifest = {}
            if isinstance(manifest.get("episodes"), list) and len(manifest["episodes"]) > 0:
                corpus_dirs.append(cur_root)
                dirnames[:] = []
                continue
        dirnames[:] = [d for d in dirnames if d not in ("data", "videos", "meta")]
    return sorted(corpus_dirs)


def prepare_teacher_demo_dirs(
    output_root: str,
    *,
    num_episodes: int = 36,
    seed: int = 7,
    backend: str = "desktop_sandbox",
) -> list[str]:
    """Generate `<5 ms` QA-verified teacher-sandbox-rollouts as per-episode shard dirs."""
    repo_candidate = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if os.path.isdir(os.path.join(repo_candidate, "avcs")) and repo_candidate not in sys.path:
        sys.path.insert(0, repo_candidate)
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    from avcs.data.lerobot_v3 import QADoctor, save_lerobot_v3_shards
    from avcs.data.provenance import DataProvenanceGate, ProvenanceError
    from avcs.data.teacher_factory import (
        TEACHER_DATASET_ID,
        _WORKFLOW_TEMPLATES,
        generate_desktop_sandbox_episode,
        generate_playwright_episodes,
        playwright_available,
    )

    gate = DataProvenanceGate(manifest_path="configs/DATA_PROVENANCE.yaml")
    dec = gate.check_source(TEACHER_DATASET_ID)
    if not dec.allowed_for_training:
        raise ProvenanceError(f"Teacher dataset blocked by DataProvenanceGate: {dec.reason}")

    mode = (backend or "auto").strip().lower()
    if mode == "auto":
        mode = "playwright" if playwright_available() else "desktop_sandbox"

    if mode == "playwright":
        episodes = generate_playwright_episodes(num_episodes=int(num_episodes), seed=int(seed))
    elif mode == "desktop_sandbox":
        episodes = [
            generate_desktop_sandbox_episode(
                template=_WORKFLOW_TEMPLATES[idx % len(_WORKFLOW_TEMPLATES)],
                seed=int(seed) + idx,
            )
            for idx in range(int(num_episodes))
        ]
    else:
        raise ValueError(f"Unsupported teacher backend: {backend}")

    os.makedirs(output_root, exist_ok=True)
    ep_dirs: list[str] = []
    for idx, ep in enumerate(episodes):
        if not ep:
            continue
        qa = QADoctor.validate_episode(ep, max_p95_sync_error_ms=5.0)
        if not qa["valid"] or not qa.get("sync_within_5ms", False):
            raise RuntimeError(f"Generated teacher episode failed <5 ms QA sync: {qa}")
        ep_dir = os.path.join(output_root, f"teacher_ep_{idx:03d}")
        save_lerobot_v3_shards([ep], ep_dir, video_mp4=False)
        meta_dir = os.path.join(ep_dir, "meta")
        os.makedirs(meta_dir, exist_ok=True)
        with open(os.path.join(meta_dir, "recording_manifest.json"), "w", encoding="utf-8") as mf:
            json.dump(
                {
                    "episode_id": str(ep[0].episode_id),
                    "dataset_id": TEACHER_DATASET_ID,
                    "backend": mode,
                    "provenance_verified": True,
                },
                mf,
                indent=2,
            )
        ep_dirs.append(ep_dir)
    return ep_dirs


def _extract_validated_split_ids(checkpoint_metadata: dict) -> tuple[set[str], set[str]]:
    raw_train_ids = checkpoint_metadata.get("windows_train_episode_ids", [])
    raw_val_ids = checkpoint_metadata.get("windows_val_episode_ids", [])
    if not isinstance(raw_train_ids, (list, tuple)) or not isinstance(raw_val_ids, (list, tuple)):
        raise RuntimeError("Fail-closed evaluation: checkpoint Windows episode IDs must be explicit lists")
    train_id_list = [str(value).strip() for value in raw_train_ids]
    val_id_list = [str(value).strip() for value in raw_val_ids]
    if any(not value or value == "None" for value in train_id_list + val_id_list):
        raise RuntimeError("Fail-closed evaluation: checkpoint contains an empty Windows episode ID")
    if len(train_id_list) != len(set(train_id_list)) or len(val_id_list) != len(set(val_id_list)):
        raise RuntimeError("Fail-closed evaluation: checkpoint contains duplicate Windows episode IDs")
    train_ids = set(train_id_list)
    val_ids = set(val_id_list)
    if not train_ids:
        raise RuntimeError("Fail-closed evaluation: checkpoint has no recorded Windows training episode IDs")
    if not val_ids:
        raise RuntimeError("Fail-closed evaluation: checkpoint has no held-out Windows episode IDs")
    if not checkpoint_metadata.get("windows_episode_split_disjoint", False) or train_ids & val_ids:
        raise RuntimeError("Fail-closed evaluation: checkpoint Windows train/validation episode IDs overlap")
    return train_ids, val_ids


def select_validation_demo_dirs(demo_dirs: list[str], checkpoint_metadata: dict) -> list[str]:
    """Fail closed unless checkpoint metadata identifies disjoint Windows validation episodes."""
    _, val_ids = _extract_validated_split_ids(checkpoint_metadata)

    id_to_dir: dict[str, str] = {}
    for demo_dir in demo_dirs:
        manifest_path = os.path.join(demo_dir, "meta", "recording_manifest.json")
        if not os.path.isfile(manifest_path):
            raise RuntimeError(f"Fail-closed evaluation: missing recording manifest at {manifest_path}")
        with open(manifest_path, "r", encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
        episode_id = str(manifest.get("episode_id") or "")
        if not episode_id:
            raise RuntimeError(f"Fail-closed evaluation: manifest has no episode_id at {manifest_path}")
        if episode_id in id_to_dir:
            raise RuntimeError(
                "Fail-closed evaluation: duplicate episode_id in mounted demos: "
                f"{episode_id!r} ({id_to_dir[episode_id]} and {demo_dir})"
            )
        id_to_dir[episode_id] = demo_dir

    missing_ids = sorted(val_ids - set(id_to_dir))
    if missing_ids:
        raise RuntimeError(f"Fail-closed evaluation: held-out episodes missing from mounted demos: {missing_ids}")
    return [id_to_dir[episode_id] for episode_id in sorted(val_ids)]


def materialize_validation_demo_dirs(
    demo_dirs: list[str],
    checkpoint_metadata: dict,
    out_root: str = "/tmp/avcs_val_episodes",
) -> list[str]:
    """Select held-out validation shard dirs for both per-episode and multi-episode corpora."""
    if demo_dirs and all(os.path.isfile(os.path.join(d, "meta", "recording_manifest.json")) for d in demo_dirs):
        return select_validation_demo_dirs(demo_dirs, checkpoint_metadata)

    _, val_ids = _extract_validated_split_ids(checkpoint_metadata)
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    if os.path.exists(out_root):
        shutil.rmtree(out_root, ignore_errors=True)
    os.makedirs(out_root, exist_ok=True)

    seen_ep_sources: dict[str, str] = {}
    ep_tables: dict[str, tuple[str, list[pa.Table]]] = {}
    val_id_array = pa.array(sorted(val_ids))

    for corpus_dir in demo_dirs:
        data_dir = os.path.join(corpus_dir, "data")
        if not os.path.isdir(data_dir):
            raise RuntimeError(f"Fail-closed evaluation: missing data/ directory in {corpus_dir}")
        pq_files: list[str] = []
        for cur_root, _, files in os.walk(data_dir):
            for fn in sorted(files):
                if fn.endswith(".parquet"):
                    pq_files.append(os.path.join(cur_root, fn))
        if not pq_files:
            raise RuntimeError(f"Fail-closed evaluation: no parquet shards found in {data_dir}")

        for pf in sorted(pq_files):
            table = pq.read_table(pf)
            if "episode_id" not in table.column_names:
                raise RuntimeError(f"Fail-closed evaluation: parquet shard missing episode_id column: {pf}")
            matched = table.filter(pc.is_in(table["episode_id"], value_set=val_id_array))
            if matched.num_rows == 0:
                continue
            unique_eps = matched["episode_id"].unique().to_pylist()
            for ep_raw in unique_eps:
                ep_id = str(ep_raw)
                sub = matched.filter(pc.equal(matched["episode_id"], ep_raw))
                prev_src = seen_ep_sources.get(ep_id)
                if prev_src is not None and prev_src != corpus_dir:
                    raise RuntimeError(
                        f"Fail-closed evaluation: duplicate episode_id {ep_id!r} across {prev_src} and {corpus_dir}"
                    )
                seen_ep_sources[ep_id] = corpus_dir
                ep_tables.setdefault(ep_id, (corpus_dir, []))[1].append(sub)

    missing_ids = sorted(val_ids - set(ep_tables))
    if missing_ids:
        raise RuntimeError(f"Fail-closed evaluation: held-out episodes missing from mounted corpus: {missing_ids}")

    val_dirs: list[str] = []
    for ep_id in sorted(val_ids):
        corpus_dir, parts = ep_tables[ep_id]
        ep_table = pa.concat_tables(parts, promote_options="default") if len(parts) > 1 else parts[0]
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", ep_id)
        ep_dir = os.path.join(out_root, f"val_{safe_id}")
        shard_dir = os.path.join(ep_dir, "data", "chunk-000")
        meta_dir = os.path.join(ep_dir, "meta")
        os.makedirs(shard_dir, exist_ok=True)
        os.makedirs(meta_dir, exist_ok=True)
        pq.write_table(ep_table, os.path.join(shard_dir, "file-000.parquet"))

        if "video_relpath" in ep_table.column_names:
            corpus_resolved = os.path.realpath(corpus_dir)
            ep_resolved = os.path.realpath(ep_dir)
            for rel_raw in ep_table["video_relpath"].unique().to_pylist():
                rel = str(rel_raw or "").strip()
                if not rel:
                    continue
                src_vid = os.path.realpath(os.path.join(corpus_resolved, rel))
                dst_vid = os.path.realpath(os.path.join(ep_resolved, rel))
                if os.path.commonpath([corpus_resolved, src_vid]) != corpus_resolved:
                    raise ValueError(f"Unsafe video_relpath escapes corpus root {corpus_dir}: {rel!r}")
                if os.path.commonpath([ep_resolved, dst_vid]) != ep_resolved:
                    raise ValueError(f"Unsafe video_relpath escapes validation dir {ep_dir}: {rel!r}")
                if not os.path.isfile(src_vid):
                    raise FileNotFoundError(f"Missing held-out RGB video for {ep_id}: {src_vid}")
                # The decoder resolves paths and only opens files inside the
                # episode shard. Kaggle also omits external symlinks from output.
                os.makedirs(os.path.dirname(dst_vid), exist_ok=True)
                shutil.copy2(src_vid, dst_vid)

        with open(os.path.join(meta_dir, "recording_manifest.json"), "w", encoding="utf-8") as mf:
            json.dump({"episode_id": ep_id, "source_corpus": corpus_dir}, mf, indent=2)
        val_dirs.append(ep_dir)

    return val_dirs


def build_step4_training_options(env: dict[str, str] | None = None) -> tuple[dict, list[str]]:
    """Build reviewed training options without launching Kaggle or touching a GPU."""
    source = os.environ if env is None else env
    lora_layers = int(source.get("AVCS_STEP4_LORA_LAYERS", "8"))
    lora_r = int(source.get("AVCS_STEP4_LORA_R", "16"))
    learning_rate = float(source.get("AVCS_STEP4_LR", "3e-4"))
    head_warmup_steps = int(
        source.get("AVCS_STEP4_HEAD_WARMUP_STEPS", "50" if lora_layers > 0 else "0")
    )
    freeze_pointer_head = source.get("AVCS_STEP4_FREEZE_POINTER_HEAD", "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    backbone_lr_raw = source.get("AVCS_STEP4_BACKBONE_LR")
    backbone_lr = (
        float(backbone_lr_raw)
        if backbone_lr_raw is not None
        else (round(learning_rate * 0.1, 12) if lora_layers > 0 else None)
    )
    mouse_move_cap_raw = source.get("AVCS_STEP4_MOUSE_MOVE_CAP", "").strip()
    mouse_move_cap = int(mouse_move_cap_raw) if mouse_move_cap_raw else None
    class_weight_mode = source.get("AVCS_STEP4_CLASS_WEIGHT_MODE", "sqrt").strip().lower()
    weight_action_raw = source.get("AVCS_STEP4_WEIGHT_ACTION", "").strip()
    weight_action = float(weight_action_raw) if weight_action_raw else None
    action_context_fusion = source.get("AVCS_STEP4_ACTION_CONTEXT_FUSION", "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    detach_action = source.get("AVCS_STEP4_DETACH_ACTION", "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    focal_gamma_raw = source.get("AVCS_STEP4_ACTION_FOCAL_GAMMA", "").strip()
    action_focal_gamma = float(focal_gamma_raw) if focal_gamma_raw else 0.0
    recency_decay_raw = source.get("AVCS_STEP4_MEMORY_RECENCY_DECAY", "").strip()
    memory_recency_decay = float(recency_decay_raw) if recency_decay_raw else 1.0
    profile = source.get("AVCS_STEP4_PROFILE", "").strip().lower()
    if profile and profile not in {"v7"}:
        raise ValueError(f"Unsupported AVCS_STEP4_PROFILE={profile!r} (expected 'v7' or empty)")
    is_v7 = profile == "v7"
    residual_decay_raw = source.get("AVCS_STEP4_TEMPORAL_RESIDUAL_DECAY", "").strip()
    temporal_residual_decay = float(residual_decay_raw) if residual_decay_raw else (0.6 if is_v7 else 1.0)
    normalize_masked_loss = source.get("AVCS_STEP4_NORMALIZE_MASKED_LOSS", "1" if is_v7 else "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    enable_stp_aux = source.get("AVCS_STEP4_ENABLE_STP_AUX", "1" if is_v7 else "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    weight_stp_aux_raw = source.get("AVCS_STEP4_WEIGHT_STP_AUX", "").strip()
    weight_stp_aux = float(weight_stp_aux_raw) if weight_stp_aux_raw else 0.25
    bbox_hw_raw = source.get("AVCS_STEP4_WINDOWS_BBOX_HALF_WIDTH", "").strip()
    windows_bbox_half_width = float(bbox_hw_raw) if bbox_hw_raw else 0.015
    pointer_kl_raw = source.get("AVCS_STEP4_WEIGHT_POINTER_KL", "").strip()
    weight_pointer_kl = float(pointer_kl_raw) if pointer_kl_raw else (0.25 if is_v7 else 0.0)
    hf_preserve_native_res = source.get("AVCS_STEP4_HF_PRESERVE_NATIVE_RES", "1" if is_v7 else "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    weight_vr_raw = source.get("AVCS_STEP4_WEIGHT_VERIFIABLE_REWARD", "").strip()
    weight_verifiable_reward = float(weight_vr_raw) if weight_vr_raw else 0.0
    sigma_raw = source.get("AVCS_STEP4_REWARD_DISTANCE_SIGMA", "").strip()
    reward_distance_sigma = float(sigma_raw) if sigma_raw else 0.05
    exclude_mouse_move_spatial = source.get("AVCS_STEP4_EXCLUDE_MOUSE_MOVE_SPATIAL_LOSS", "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    guard_score_mode = source.get("AVCS_STEP4_GUARD_SCORE_MODE", "macro_recall").strip().lower()
    if guard_score_mode not in {"macro_recall", "balanced_wilson"}:
        raise ValueError(
            f"Invalid AVCS_STEP4_GUARD_SCORE_MODE={guard_score_mode!r} (expected 'macro_recall' or 'balanced_wilson')"
        )
    freeze_spatial_keep_lora = source.get("AVCS_STEP4_FREEZE_SPATIAL_KEEP_LORA", "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    resume_checkpoint = source.get("AVCS_STEP4_RESUME_CHECKPOINT", "").strip() or None
    if lora_layers < 0 or lora_r <= 0 or learning_rate <= 0 or head_warmup_steps < 0:
        raise ValueError("Step 4 training config requires nonnegative LoRA layers and positive rank/LR")
    if freeze_pointer_head and lora_layers > 0:
        raise ValueError("LoRA cannot be enabled while AVCS_STEP4_FREEZE_POINTER_HEAD=1")
    if freeze_spatial_keep_lora and freeze_pointer_head:
        raise ValueError("AVCS_STEP4_FREEZE_SPATIAL_KEEP_LORA cannot be combined with AVCS_STEP4_FREEZE_POINTER_HEAD=1")
    if lora_layers > 0 and backbone_lr is not None and backbone_lr <= 0:
        raise ValueError("LoRA is enabled but AVCS_STEP4_BACKBONE_LR is not positive")
    if mouse_move_cap is not None and mouse_move_cap < 1:
        raise ValueError("AVCS_STEP4_MOUSE_MOVE_CAP must be >= 1")
    if class_weight_mode not in {"sqrt", "inverse", "effective"}:
        raise ValueError(
            f"Invalid AVCS_STEP4_CLASS_WEIGHT_MODE={class_weight_mode!r} (expected 'sqrt', 'inverse', or 'effective')"
        )
    if weight_action is not None and weight_action <= 0:
        raise ValueError("AVCS_STEP4_WEIGHT_ACTION must be > 0")
    if action_focal_gamma < 0.0:
        raise ValueError("AVCS_STEP4_ACTION_FOCAL_GAMMA must be >= 0")
    if not 0.0 < memory_recency_decay <= 1.0:
        raise ValueError("AVCS_STEP4_MEMORY_RECENCY_DECAY must be in (0, 1]")
    if not 0.0 < temporal_residual_decay <= 1.0:
        raise ValueError("AVCS_STEP4_TEMPORAL_RESIDUAL_DECAY must be in (0, 1]")
    if weight_stp_aux < 0.0:
        raise ValueError("AVCS_STEP4_WEIGHT_STP_AUX must be >= 0")
    if weight_verifiable_reward < 0.0:
        raise ValueError("AVCS_STEP4_WEIGHT_VERIFIABLE_REWARD must be >= 0")
    if reward_distance_sigma < 0.0:
        raise ValueError("AVCS_STEP4_REWARD_DISTANCE_SIGMA must be >= 0")
    if weight_pointer_kl < 0.0:
        raise ValueError("AVCS_STEP4_WEIGHT_POINTER_KL must be >= 0")
    if not 0.005 <= windows_bbox_half_width <= 0.10:
        raise ValueError("AVCS_STEP4_WINDOWS_BBOX_HALF_WIDTH must be in [0.005, 0.10]")

    options = [
        "--lora-layers", str(lora_layers),
        "--lora-r", str(lora_r),
        "--lr", str(learning_rate),
        "--class-weight-mode", class_weight_mode,
    ]
    if head_warmup_steps:
        options.extend(["--head-warmup-steps", str(head_warmup_steps)])
    if freeze_pointer_head:
        options.append("--freeze-pointer-head")
    if backbone_lr is not None:
        options.extend(["--backbone-lr", str(backbone_lr)])
    if mouse_move_cap is not None:
        options.extend(["--mouse-move-cap", str(mouse_move_cap)])
    if weight_action is not None:
        options.extend(["--weight-action", str(weight_action)])
    if action_context_fusion:
        options.append("--enable-action-context-fusion")
    if detach_action:
        options.append("--detach-action-from-backbone")
    if action_focal_gamma > 0.0:
        options.extend(["--action-focal-gamma", str(action_focal_gamma)])
    if memory_recency_decay < 1.0:
        options.extend(["--memory-recency-decay", str(memory_recency_decay)])
    if temporal_residual_decay < 1.0:
        options.extend(["--temporal-residual-decay", str(temporal_residual_decay)])
    if normalize_masked_loss:
        options.append("--normalize-masked-loss")
    if enable_stp_aux:
        options.extend(["--enable-stp-aux", "--weight-stp-aux", str(weight_stp_aux)])
    if is_v7 or bbox_hw_raw:
        options.extend(["--windows-bbox-half-width", str(windows_bbox_half_width)])
    if weight_pointer_kl > 0.0:
        options.extend(["--weight-pointer-kl", str(weight_pointer_kl)])
    if hf_preserve_native_res:
        options.append("--hf-preserve-native-res")
    if weight_verifiable_reward > 0.0:
        options.extend([
            "--weight-verifiable-reward", str(weight_verifiable_reward),
            "--reward-distance-sigma", str(reward_distance_sigma),
        ])
    if exclude_mouse_move_spatial:
        options.append("--exclude-mouse-move-spatial-loss")
    if guard_score_mode != "macro_recall":
        options.extend(["--guard-score-mode", guard_score_mode])
    if freeze_spatial_keep_lora:
        options.append("--freeze-spatial-keep-lora")
    if resume_checkpoint:
        options.extend(["--resume-checkpoint", resume_checkpoint])
    validation_ids = source.get("AVCS_STEP4_VALIDATION_IDS", "").strip()
    if validation_ids:
        options.extend(["--windows-validation-ids", validation_ids])
    config = {
        "lora_layers": lora_layers,
        "lora_r": lora_r,
        "learning_rate": learning_rate,
        "backbone_lr": backbone_lr,
        "head_warmup_steps": head_warmup_steps,
        "freeze_pointer_head": freeze_pointer_head,
        "mouse_move_cap": mouse_move_cap,
        "class_weight_mode": class_weight_mode,
        "weight_action": weight_action,
        "action_context_fusion": action_context_fusion,
        "detach_action_from_backbone": detach_action,
        "action_focal_gamma": action_focal_gamma,
        "memory_recency_decay": memory_recency_decay,
        "temporal_residual_decay": temporal_residual_decay,
        "normalize_masked_loss": normalize_masked_loss,
        "enable_stp_aux": enable_stp_aux,
        "weight_stp_aux": weight_stp_aux,
        "windows_bbox_half_width": windows_bbox_half_width,
        "weight_pointer_kl": weight_pointer_kl,
        "hf_preserve_native_res": hf_preserve_native_res,
        "weight_verifiable_reward": weight_verifiable_reward,
        "reward_distance_sigma": reward_distance_sigma,
        "exclude_mouse_move_spatial_loss": exclude_mouse_move_spatial,
        "guard_score_mode": guard_score_mode,
        "freeze_spatial_keep_lora": freeze_spatial_keep_lora,
        "resume_checkpoint": resume_checkpoint,
    }
    return config, options


def build_step4_data_options(env: dict[str, str] | None = None) -> tuple[dict, list[str]]:
    """Configure Stage-1 grounding replay alongside sequential Windows episodes."""
    source = os.environ if env is None else env
    replay_samples = int(source.get("AVCS_STEP4_GROUNDING_REPLAY_SAMPLES", "1200"))
    windows_mix_ratio = float(source.get("AVCS_STEP4_WINDOWS_MIX_RATIO", "0.40"))
    cache_dir = source.get(
        "AVCS_STEP4_CACHE_DIR", "/kaggle/working/avcs_step4_cache"
    ).strip()
    max_elements_raw = source.get("AVCS_STEP4_MAX_ELEMENTS_PER_IMAGE", "").strip()
    max_elements_per_image = int(max_elements_raw) if max_elements_raw else None
    if max_elements_per_image is not None and max_elements_per_image < 1:
        raise ValueError("AVCS_STEP4_MAX_ELEMENTS_PER_IMAGE must be >= 1")
    if replay_samples < 0:
        raise ValueError("Grounding replay sample count must be nonnegative")
    if not 0.05 <= windows_mix_ratio <= 0.45:
        raise ValueError("Windows mix ratio must be between 0.05 and 0.45")
    if not cache_dir:
        raise ValueError("Step 4 cache directory must be a non-empty writable path")
    dataset_source = "mixed" if replay_samples else "lerobot_v3"
    options = ["--cache-dir", cache_dir]
    if max_elements_per_image is not None:
        options.extend(["--max-elements-per-image", str(max_elements_per_image)])
    min_replay_samples = min(600, replay_samples)
    if replay_samples:
        options.extend([
            "--hf-samples", str(replay_samples),
            "--windows-mix-ratio", str(windows_mix_ratio),
            "--min-grounding-replay-samples", str(min_replay_samples),
        ])
    cfg = {
        "dataset_source": dataset_source,
        "grounding_replay_samples": replay_samples,
        "windows_mix_ratio": windows_mix_ratio,
        "min_grounding_replay_samples": min_replay_samples,
        "cache_dir": cache_dir,
    }
    if max_elements_per_image is not None:
        cfg["max_elements_per_image"] = max_elements_per_image
    return cfg, options


def build_step4_output_paths(
    env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Keep all mutable training artifacts outside Kaggle's read-only input mount."""
    source = os.environ if env is None else env
    output_root = source.get(
        "AVCS_STEP4_OUTPUT_DIR", "/kaggle/working/avcs_step4_output"
    ).strip()
    if not output_root:
        raise ValueError("Step 4 output directory must be a non-empty writable path")
    output_root = os.path.normpath(output_root)
    portable_root = output_root.replace("\\", "/")
    if portable_root == "/kaggle/input" or portable_root.startswith("/kaggle/input/"):
        raise ValueError("Step 4 output directory must not be inside read-only /kaggle/input")
    results_dir = os.path.join(output_root, "results")
    return {
        "root": output_root,
        "teacher_dir": os.path.join(output_root, "teacher_stage2"),
        "save_dir": os.path.join(output_root, "checkpoints_step4_windows"),
        "overlay_dir": os.path.join(output_root, "overlays_step4"),
        "results_dir": results_dir,
        "windows_result": os.path.join(results_dir, "windows_step4_stage2.json"),
        "showdown_result": os.path.join(results_dir, "showdown_step4_parity_100.json"),
        "zip_path": "/kaggle/working/avcs_step4_windows_stage2_results.zip",
    }


def build_step4_action_prompt_options() -> list[str]:
    """Keep action labels and payloads out of model-visible prompt text."""
    return ["--no-action-suffix"]


def main() -> None:
    print("Step 4 Windows Stage 2 + Pruner: Environment & GPU Check", flush=True)
    import torch

    print(
        "PyTorch:",
        torch.__version__,
        "| CUDA:",
        torch.cuda.is_available(),
        "| GPUs:",
        torch.cuda.device_count(),
        flush=True,
    )

    tf_ver = os.environ.get("AVCS_TRANSFORMERS_VERSION", "4.51.3").strip()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            f"transformers=={tf_ver}",
            "accelerate",
            "datasets",
            "qwen-vl-utils==0.0.8",
            "torchvision",
            "pyyaml",
            "pyarrow",
            "av",
        ],
        check=True,
    )

    source_bundle = os.environ.get("AVCS_SOURCE_BUNDLE_DIR", "").strip()
    git_repo = os.environ.get("AVCS_GIT_REPO", "https://github.com/nandkishorrathodk-art/AVC.git")
    git_branch = os.environ.get("AVCS_GIT_BRANCH", "option-a-p0-fixes")
    if source_bundle:
        repo = os.path.abspath(source_bundle)
        required = (os.path.join(repo, "avcs"), os.path.join(repo, "kaggle", "train_vla_gui_actor.py"))
        if not all(os.path.exists(path) for path in required):
            raise RuntimeError(f"AVCS_SOURCE_BUNDLE_DIR is incomplete: {repo}")
        print(f"[SOURCE] Using private Kaggle source bundle at {repo}", flush=True)
        revision_path = os.path.join(repo, "SOURCE_REVISION")
        if os.path.isfile(revision_path):
            print(f"[SOURCE] Bundle revision: {open(revision_path, encoding='utf-8').read().strip()}", flush=True)
    else:
        repo = "/tmp/AVC"
        git_env = _git_env(git_repo, os.environ.copy())
        if not os.path.exists(repo):
            if "github.com" in git_repo and not git_env.get("GIT_CONFIG_VALUE_0"):
                raise RuntimeError("Private AVCS checkout requires Kaggle Secret GITHUB_TOKEN (Contents: read).")
            subprocess.run(
                ["git", "clone", "-b", git_branch, git_repo, repo],
                check=True,
                env=git_env,
            )
        os.chdir(repo)
        subprocess.run(["git", "fetch", "origin", git_branch], check=True, env=git_env)
        subprocess.run(["git", "checkout", git_branch], check=True, env=git_env)
        subprocess.run(["git", "pull", "origin", git_branch], check=True, env=git_env)
        subprocess.run(["git", "log", "-1", "--format=%H%n%s"], check=True)
    os.chdir(repo)
    if not source_bundle:
        subprocess.run(["git", "log", "-1", "--format=%H%n%s"], check=True)

    ms_ref_ready = "/tmp/GUI-Actor/src/gui_actor/modeling_qwen25vl.py"
    gui_actor_ref = os.environ.get("AVCS_GUI_ACTOR_REF", "").strip()
    if not os.path.isfile(ms_ref_ready):
        if os.path.exists("/tmp/GUI-Actor"):
            shutil.rmtree("/tmp/GUI-Actor", ignore_errors=True)
        if gui_actor_ref:
            subprocess.run(
                ["git", "clone", "https://github.com/microsoft/GUI-Actor.git", "/tmp/GUI-Actor"],
                check=True,
            )
            subprocess.run(["git", "-C", "/tmp/GUI-Actor", "checkout", gui_actor_ref], check=True)
        else:
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/microsoft/GUI-Actor.git", "/tmp/GUI-Actor"],
                check=True,
            )
    pinned_ga = subprocess.run(
        ["git", "-C", "/tmp/GUI-Actor", "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    if pinned_ga.returncode == 0 and pinned_ga.stdout.strip():
        print(f"[GUI-ACTOR-SRC] Using GUI-Actor commit {pinned_ga.stdout.strip()}", flush=True)

    use_teacher_factory = os.environ.get("AVCS_STEP4_USE_TEACHER_FACTORY", "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    teacher_episodes = int(os.environ.get("AVCS_STEP4_TEACHER_EPISODES", "54"))
    teacher_backend = os.environ.get("AVCS_STEP4_TEACHER_BACKEND", "desktop_sandbox")
    demo_dirs: list[str] = []
    if not use_teacher_factory:
        demo_dirs = find_verified_corpus_dirs()
    if use_teacher_factory or len(demo_dirs) == 0:
        allow_fallback = use_teacher_factory or os.environ.get("AVCS_STEP4_ALLOW_TEACHER_FALLBACK", "1").strip().lower() in {
            "1", "true", "yes", "on"
        }
        if not allow_fallback:
            raise RuntimeError("Fail-closed Step 4 gate: no verified demo_10+ dirs found under /kaggle/input/!")
        teacher_root = build_step4_output_paths()["teacher_dir"]
        demo_dirs = prepare_teacher_demo_dirs(
            teacher_root,
            num_episodes=teacher_episodes,
            backend=teacher_backend,
        )
        print(
            f"Staged {len(demo_dirs)} QA-verified (<5ms) teacher-sandbox-rollouts episodes in {teacher_root}",
            flush=True,
        )
    else:
        print(f"Verified Windows demos ({len(demo_dirs)} dirs): {demo_dirs}", flush=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = repo

    max_pixels = os.environ.get("AVCS_STEP4_MAX_PIXELS", "752640")
    eval_prior_context = os.environ.get("AVCS_STEP4_EVAL_PRIOR_CONTEXT", "motor")
    if eval_prior_context not in ("motor", "recorded", "missing"):
        raise ValueError(f"Invalid Windows evaluation prior context: {eval_prior_context!r}")
    epochs = os.environ.get("AVCS_STEP4_EPOCHS", "8")
    training_config, training_options = build_step4_training_options()
    data_config, data_options = build_step4_data_options()
    lora_layers = training_config["lora_layers"]
    lora_r = training_config["lora_r"]
    learning_rate = training_config["learning_rate"]
    backbone_lr = training_config["backbone_lr"]
    freeze_pointer_head = training_config["freeze_pointer_head"]
    output_paths = build_step4_output_paths()
    save_dir = output_paths["save_dir"]

    print(
        f"Training config: lora_layers={lora_layers}, lora_r={lora_r}, "
        f"pointer_frozen={freeze_pointer_head}, lr={learning_rate:.2e}, "
        f"backbone_lr={'trainer default' if backbone_lr is None else f'{backbone_lr:.2e}'}, "
        f"epochs={epochs}, max_pixels={max_pixels}; token pruning OFF; "
        f"data={data_config}; output_dir={output_paths['root']}",
        flush=True,
    )

    train_cmd = [
        sys.executable,
        "-u",
        "kaggle/train_vla_gui_actor.py",
        "--fail-closed",
        "--model-backend",
        "gui_actor_3b",
        "--dataset-source",
        data_config["dataset_source"],
        "--dataset-paths",
        *demo_dirs,
        "--enable-rolling-kv",
        "--enable-scroll",
        "--enable-flow-drag",
        "--enable-key-payload",
        "--preserve-aspect",
        "--max-pixels",
        str(max_pixels),
        "--epochs",
        str(epochs),
        "--batch-size",
        "1",
        "--grad-accum-steps",
        "2",
        "--log-interval",
        "20",
        "--subgoal-dropout",
        os.environ.get("AVCS_STEP4_SUBGOAL_DROPOUT", "0.5"),
        "--windows-context-dropout",
        os.environ.get("AVCS_STEP4_WINDOWS_CONTEXT_DROPOUT", "0.25"),
        "--windows-class-max-weight",
        os.environ.get("AVCS_STEP4_CLASS_MAX_WEIGHT", "12.0"),
        "--no-early-abort",
        "--save-dir",
        save_dir,
    ]
    train_cmd.extend(build_step4_action_prompt_options())
    train_cmd.extend(training_options)
    train_cmd.extend(data_options)
    if os.environ.get("AVCS_STEP4_DOWNLOAD_HF_MODEL", "1").strip().lower() in {"1", "true", "yes", "on"}:
        from huggingface_hub import snapshot_download

        print("[HF] Staging microsoft/GUI-Actor-3B-Qwen2.5-VL into local HF cache...", flush=True)
        snapshot_download("microsoft/GUI-Actor-3B-Qwen2.5-VL")
    print("\nStep 4-Train: Sequential Stage 2 LoRA + pointer training (Token Pruning OFF)...", flush=True)
    rc = run_live(train_cmd, "/kaggle/working/step4_train.log", env)
    if rc != 0:
        raise RuntimeError(f"Step 4 training failed with exit code {rc}")

    best_ckpt = os.path.join(save_dir, "gui_actor_step6_2_best.pt")
    if not os.path.isfile(best_ckpt):
        best_ckpt = os.path.join(save_dir, f"gui_actor_step6_2_epoch_{epochs}.pt")
    print(f"\nStep 4-Eval: Evaluating Best Checkpoint -> {best_ckpt}", flush=True)
    checkpoint_metadata = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    val_demo_dirs = materialize_validation_demo_dirs(demo_dirs, checkpoint_metadata)
    print(
        "Held-out Windows validation episode IDs: "
        f"{sorted(checkpoint_metadata['windows_val_episode_ids'])}",
        flush=True,
    )

    ov_dir = output_paths["overlay_dir"]
    results_dir = output_paths["results_dir"]
    os.makedirs(ov_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    win_out = output_paths["windows_result"]
    # Rolling-memory inference must see every frame in order. A balanced 200-row
    # subset drops intervening frames and changes the state being evaluated.
    rc_win = run_live(
        [
            sys.executable,
            "-u",
            "-m",
            "avcs.train.overfit_check",
            "--model-backend",
            "gui_actor_3b",
            "--checkpoint",
            best_ckpt,
            "--dataset-paths",
            *val_demo_dirs,
            "--all-samples",
            "--eval-prior-context",
            eval_prior_context,
            "--max-pixels",
            str(max_pixels),
            "--steps",
            "0",
            *build_step4_action_prompt_options(),
            "--micro-batch-size",
            "1",
            "--export-overlays-dir",
            ov_dir,
            "--export-overlays-count",
            "15",
            "--output",
            win_out,
        ],
        "/kaggle/working/step4_eval_windows.log",
        env,
    )
    if rc_win != 0:
        raise RuntimeError(f"Step 4 Windows eval failed with exit code {rc_win}")

    sd_out = output_paths["showdown_result"]
    rc_sd = run_live(
        [
            sys.executable,
            "-u",
            "kaggle/eval_gui_actor_showdown.py",
            "--model-name",
            "microsoft/GUI-Actor-3B-Qwen2.5-VL",
            "--checkpoint",
            best_ckpt,
            "--max-pixels",
            "1003520",
            "--limit",
            "100",
            "--output",
            sd_out,
        ],
        "/kaggle/working/step4_eval_showdown_100.log",
        env,
    )
    if rc_sd != 0:
        raise RuntimeError(f"Step 4 Showdown parity check failed with exit code {rc_sd}")

    zip_best_only = os.environ.get("AVCS_STEP4_ZIP_BEST_ONLY", "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    zip_path = output_paths["zip_path"]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel_dir in (save_dir, results_dir, ov_dir):
            if not os.path.isdir(rel_dir):
                continue
            for root_d, _, files in os.walk(rel_dir):
                for fn in files:
                    if zip_best_only and fn.endswith(".pt") and fn != os.path.basename(best_ckpt):
                        continue
                    if fn.endswith((".json", ".pt", ".png")):
                        fp = os.path.join(root_d, fn)
                        zf.write(fp, arcname=os.path.relpath(fp, output_paths["root"]))
        for log_fn in (
            "step4_train.log",
            "step4_eval_windows.log",
            "step4_eval_showdown_100.log",
        ):
            lp = os.path.join("/kaggle/working", log_fn)
            if os.path.isfile(lp):
                zf.write(lp, arcname=f"logs/{log_fn}")
    print(f"\nDownload ready: {zip_path}", flush=True)


if __name__ == "__main__":
    main()
