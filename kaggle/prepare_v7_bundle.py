"""Stage a clean local Kaggle v7 bundle (122 QA-passing win11 episodes + pinned source).

Zero network calls. Reads ``runs/recordings_cleaned_v7`` (never mutates raw recordings),
filters strictly to episodes passing ``QADoctor(<5ms)``, consolidates Parquet + hardlinked
MP4s with a root ``manifest.json`` compatible with ``find_verified_corpus_dirs()``, and
packages a CRC-verified ``avcs_source.zip`` + ``AVCS_STEP4_PROFILE=v7`` kernel metadata.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Sequence
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from avcs.data.lerobot_v3 import QADoctor, load_lerobot_v3_shards  # noqa: E402
from avcs.protocol.motor_context import ACTION_VOCAB_10  # noqa: E402


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_digest(tree: Path) -> str:
    digest = hashlib.sha256()
    for name in sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*") if p.is_file()):
        if name != "SOURCE_REVISION":
            digest.update(f"{_sha256_bytes((tree / name).read_bytes())}  {name}\n".encode("utf-8"))
    return digest.hexdigest()


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage_clean_corpus_dataset(
    cleaned_root: Path,
    corpus_out: Path,
    *,
    dataset_slug: str = "nandkishorrathod/avcs-win11-v7-qa-clean",
    max_p95_sync_ms: float = 5.0,
) -> Dict[str, Any]:
    """Consolidate strictly QA-passing (<5 ms) cleaned episodes into one Kaggle dataset dir."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not cleaned_root.is_dir():
        raise FileNotFoundError(f"Cleaned corpus root not found: {cleaned_root}")
    if corpus_out.resolve() == cleaned_root.resolve():
        raise ValueError("corpus_out must differ from cleaned_root")

    if corpus_out.exists():
        shutil.rmtree(corpus_out)
    data_out = corpus_out / "data" / "chunk-000"
    vid_out = corpus_out / "videos" / "chunk-000"
    data_out.mkdir(parents=True, exist_ok=True)
    vid_out.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, Any]] = []
    manifest_eps: List[Dict[str, Any]] = []
    action_counts: Counter[str] = Counter()
    skipped = 0

    for child in sorted(cleaned_root.iterdir()):
        if not child.is_dir() or not (child / "data").is_dir():
            continue
        pqs = sorted((child / "data").rglob("*.parquet"))
        if not pqs:
            continue
        eps = load_lerobot_v3_shards(child, decode_video_frames=False, require_decoded_frames=False)
        passing_ids: set[str] = set()
        for ep in eps:
            qa = QADoctor.validate_episode(ep, max_p95_sync_error_ms=max_p95_sync_ms)
            if qa["valid"] and qa.get("sync_within_5ms", False):
                passing_ids.add(str(ep[0].episode_id))
            else:
                skipped += 1
        if not passing_ids:
            continue

        raw_rows: List[Dict[str, Any]] = []
        for pf in pqs:
            raw_rows.extend(pq.read_table(pf).to_pylist())

        by_ep: Dict[str, List[Dict[str, Any]]] = {}
        for row in raw_rows:
            eid = str(row.get("episode_id") or "")
            if eid in passing_ids:
                by_ep.setdefault(eid, []).append(row)

        for eid, rows in sorted(by_ep.items()):
            rows.sort(key=lambda r: int(r.get("step_index", 0)))
            vid_rel = str(rows[0].get("video_relpath") or "")
            if not vid_rel:
                skipped += 1
                continue
            src_vid = child / vid_rel
            if not src_vid.is_file():
                skipped += 1
                continue
            dst_rel = f"videos/chunk-000/{src_vid.name}"
            _link_or_copy(src_vid, corpus_out / dst_rel)
            for row in rows:
                row["video_relpath"] = dst_rel
                ak = int(row.get("action_kind", -1))
                action_counts[ACTION_VOCAB_10[ak] if 0 <= ak < len(ACTION_VOCAB_10) else str(ak)] += 1
            all_rows.extend(rows)
            manifest_eps.append({
                "episode_id": eid,
                "source_dir": child.name,
                "steps": len(rows),
                "video_relpath": dst_rel,
            })

    if not all_rows:
        raise RuntimeError(f"Zero <{max_p95_sync_ms:g} ms QA-passing episodes found in {cleaned_root}")

    pq.write_table(pa.Table.from_pylist(all_rows), data_out / "file-000.parquet")
    manifest = {
        "schema_version": 1,
        "max_p95_sync_ms": max_p95_sync_ms,
        "episode_count": len(manifest_eps),
        "skipped_episode_count": skipped,
        "total_steps": len(all_rows),
        "action_counts": dict(sorted(action_counts.items())),
        "episodes": manifest_eps,
    }
    (corpus_out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (corpus_out / "dataset-metadata.json").write_text(
        json.dumps({
            "title": "AVCS Win11 v7 QA-Clean Corpus",
            "id": dataset_slug,
            "licenses": [{"name": "other"}],
        }, indent=2),
        encoding="utf-8",
    )
    return manifest


def stage_v7_source_and_kernel(
    destination: Path,
    *,
    corpus_slug: str = "nandkishorrathod/avcs-win11-v7-qa-clean",
    source_slug: str = "nandkishorrathod/avcs-step4-v7-source",
    kernel_slug: str = "nandkishorrathod/avcs-step-4-windows-stage-2-v7",
) -> str:
    """Stage CRC-verified ``avcs_source.zip`` + ``AVCS_STEP4_PROFILE=v7`` Kaggle kernel."""
    files_raw = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "avcs", "avcs_sdk", "forge", "benchmarks"],
        cwd=ROOT,
    ).decode("utf-8").split("\0")
    names = {n for n in files_raw if n.endswith(".py") and (ROOT / n).is_file()}
    names.update({
        "avcs/protocol/motor_context.py",
        "avcs/runtime/duplex_bus.py",
        "benchmarks/bench_live_task_suite.py",
        "DATA_PROVENANCE.yaml",
        "pyproject.toml",
        "kaggle/run_step4_windows_stage2.py",
        "kaggle/train_vla_gui_actor.py",
        "kaggle/eval_gui_actor_showdown.py",
        "scripts/clean_windows_corpus.py",
    })
    source_dir = destination / "source"
    kernel_dir = destination / "kernel"
    source_dir.mkdir(parents=True, exist_ok=True)
    kernel_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory() as tmp:
        tree = Path(tmp) / "avcs_source"
        for name in sorted(names):
            src = ROOT / name
            if not src.is_file():
                continue
            dst = tree / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
        digest = _source_digest(tree)
        (tree / "SOURCE_REVISION").write_bytes(digest.encode("ascii"))
        archive = source_dir / "avcs_source.zip"
        with zipfile.ZipFile(archive, "w") as out_zip:
            for name in sorted(names | {"SOURCE_REVISION"}):
                fpath = tree / name
                if fpath.is_file():
                    out_zip.writestr(
                        zipfile.ZipInfo(f"avcs_source/{name}"),
                        fpath.read_bytes(),
                        compress_type=zipfile.ZIP_DEFLATED,
                    )
        with zipfile.ZipFile(archive) as chk:
            if chk.testzip() is not None:
                raise RuntimeError("avcs_source.zip failed CRC verification")

    (source_dir / "dataset-metadata.json").write_text(
        json.dumps({
            "title": "AVCS Step 4 v7 Private Source",
            "id": source_slug,
            "licenses": [{"name": "other"}],
        }, indent=2),
        encoding="utf-8",
    )
    corpus_ds_name = corpus_slug.split("/")[-1]
    source_ds_name = source_slug.split("/")[-1]
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps({
            "id": kernel_slug,
            "title": "AVCS Step 4 Windows Stage 2 v7",
            "code_file": "run_kernel.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [corpus_slug, source_slug],
            "kernel_sources": [],
            "competition_sources": [],
            "model_sources": [],
            "machine_shape": "NvidiaTeslaT4",
        }, indent=2),
        encoding="utf-8",
    )
    (kernel_dir / "run_kernel.py").write_text(
        f'''"""Kaggle entry point for AVCS Step 4 v7 (cleaned corpus + anchor KL + native PNG replay)."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import zipfile


def main() -> None:
    expected = "{digest}"
    input_root = Path("/kaggle/input")
    mounted_root = input_root / "{source_ds_name}"
    source_root = Path("/tmp/avcs_source")
    tree_matches = [
        p.parent for p in input_root.rglob("SOURCE_REVISION")
        if p.is_file() and p.read_text(encoding="utf-8").strip() == expected
    ]
    if len(tree_matches) == 1:
        source_root = tree_matches[0]
    elif len(tree_matches) > 1:
        raise RuntimeError(f"Multiple SOURCE_REVISION trees match {{expected[:12]}}: {{tree_matches}}")
    else:
        archive = mounted_root / "avcs_source.zip"
        if not archive.is_file():
            matches = list(input_root.rglob("avcs_source.zip"))
            if len(matches) != 1:
                found_revs = [
                    f"{{p.parent}}:{{p.read_text(encoding='utf-8').strip()[:12]}}"
                    for p in input_root.rglob("SOURCE_REVISION") if p.is_file()
                ]
                raise RuntimeError(
                    f"Expected avcs_source.zip or SOURCE_REVISION matching {{expected[:12]}}; "
                    f"found_zips={{len(matches)}}, found_trees={{found_revs}}"
                )
            archive = matches[0]
        with zipfile.ZipFile(archive) as zf:
            if zf.testzip() is not None:
                raise RuntimeError("Corrupt avcs_source.zip")
            for member in zf.infolist():
                target = (source_root.parent / member.filename).resolve()
                if not target.is_relative_to(source_root.parent.resolve()):
                    raise RuntimeError(f"Unsafe zip member: {{member.filename}}")
            zf.extractall(source_root.parent)
        actual = (source_root / "SOURCE_REVISION").read_text(encoding="utf-8").strip()
        if actual != expected:
            raise RuntimeError(f"SOURCE_REVISION mismatch: expected={{expected}} actual={{actual}}")

    corpus_dir = input_root / "{corpus_ds_name}"
    if not (corpus_dir / "manifest.json").is_file():
        hits = [p.parent for p in input_root.rglob("manifest.json") if (p.parent / "data").is_dir()]
        if len(hits) != 1:
            raise RuntimeError(f"Expected one v7 corpus manifest.json; found {{hits}}")
        corpus_dir = hits[0]

    os.environ.update({{
        "PYTHONUNBUFFERED": "1",
        "AVCS_SOURCE_BUNDLE_DIR": str(source_root),
        "AVCS_STEP4_CORPUS_DIR": str(corpus_dir),
        "AVCS_STEP4_PROFILE": "v7",
        "AVCS_STEP4_USE_TEACHER_FACTORY": "0",
        "AVCS_STEP4_ALLOW_TEACHER_FALLBACK": "0",
        "AVCS_STEP4_GROUNDING_REPLAY_SAMPLES": "2400",
        "AVCS_STEP4_WINDOWS_MIX_RATIO": "0.40",
        "AVCS_STEP4_EPOCHS": "3",
        "AVCS_STEP4_MAX_PIXELS": "752640",
        "AVCS_STEP4_LORA_LAYERS": "8",
        "AVCS_STEP4_LORA_R": "16",
        "AVCS_STEP4_LR": "3e-4",
        "AVCS_STEP4_BACKBONE_LR": "1e-5",
        "AVCS_STEP4_HEAD_WARMUP_STEPS": "50",
        "AVCS_STEP4_ZIP_BEST_ONLY": "1",
    }})
    os.chdir(source_root)
    subprocess.run([sys.executable, "-u", "kaggle/run_step4_windows_stage2.py"], check=True, env=os.environ.copy())


if __name__ == "__main__":
    main()
''',
        encoding="utf-8",
    )
    return digest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage a local Kaggle v7 dataset + source + kernel bundle (no network calls).")
    parser.add_argument("--cleaned-root", type=Path, default=ROOT / "runs/recordings_cleaned_v7")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/kaggle_v7_ready")
    parser.add_argument("--max-p95-sync-ms", type=float, default=5.0)
    parser.add_argument("--skip-corpus", action="store_true")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"output_dir": str(args.output_dir)}
    if not args.skip_corpus:
        summary["corpus"] = stage_clean_corpus_dataset(
            args.cleaned_root,
            args.output_dir / "corpus",
            max_p95_sync_ms=args.max_p95_sync_ms,
        )
    summary["source_sha256"] = stage_v7_source_and_kernel(args.output_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
