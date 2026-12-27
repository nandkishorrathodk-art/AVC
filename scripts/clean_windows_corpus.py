"""Offline auditor & non-destructive cleaner for recorded Windows LeRobot v3 corpora.

Read-only by default against ``--input-root``. When ``--output-dir`` is provided,
writes cleaned Parquet/JSONL copies (never mutating raw recordings in place):
  1. Merges duplicate ``left_click -> double_click`` pairs (<= 500 ms, <= 4 px)
     by upgrading click 1's pre-action frame onto the ``double_click`` step.
  2. Collapses consecutive OS auto-repeat spam for ``win`` / ``ctrl+win``
     hotkeys (<= 600 ms) keeping the onset step.
  3. Audits ``drag_start`` rows where ``cursor_pre_xy == drag_trajectory_xy[0]``
     (does not invent fake prior cursor positions).
  4. Reports scroll clipping (|delta| >= 10), stop coverage, Win32 VK >= 128
     hotkeys, resolution/DPI distribution, and optional Showdown-557 frame overlap.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from avcs.data.lerobot_v3 import (
    LeRobotV3TrajectoryEpisode,
    load_lerobot_v3_shards,
)
from avcs.protocol.motor_context import ACTION_VOCAB_10

_DEMO_VERIFIED_RE = re.compile(r"^demo_(\d+)$")
_WIN11_RE = re.compile(r"^win11_\d+")
_REPEAT_HOTKEYS = frozenset({"win", "ctrl+win"})


def discover_corpus_dirs(
    input_root: Path,
    *,
    include_demos: bool = True,
    include_win11: bool = True,
    min_demo_index: int = 10,
    max_demo_index: int = 99,
) -> List[Path]:
    """Return sorted verified ``demo_10..99`` and/or ``win11_*`` dirs containing ``data/``."""
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input root not found: {input_root}")
    found: List[Path] = []
    for child in sorted(input_root.iterdir()):
        if not child.is_dir() or not (child / "data").is_dir():
            continue
        m_demo = _DEMO_VERIFIED_RE.match(child.name)
        if m_demo and include_demos:
            idx = int(m_demo.group(1))
            if min_demo_index <= idx <= max_demo_index:
                found.append(child)
            continue
        if _WIN11_RE.match(child.name) and include_win11:
            found.append(child)
    return found


def _px_dist(
    a: Sequence[float],
    b: Sequence[float],
    screen_w: int,
    screen_h: int,
) -> float:
    dx = (float(a[0]) - float(b[0])) * max(1, int(screen_w))
    dy = (float(a[1]) - float(b[1])) * max(1, int(screen_h))
    return math.hypot(dx, dy)


def _upgrade_click_to_double_click(
    click1: LeRobotV3TrajectoryEpisode,
    dbl: LeRobotV3TrajectoryEpisode,
) -> LeRobotV3TrajectoryEpisode:
    return LeRobotV3TrajectoryEpisode(
        episode_id=click1.episode_id,
        step_index=click1.step_index,
        video_frame_index=click1.video_frame_index,
        frame_present_ns=click1.frame_present_ns,
        frame_verified_ns=click1.frame_verified_ns,
        action_event_ns=click1.action_event_ns,
        screen_width=click1.screen_width,
        screen_height=click1.screen_height,
        dpi_scale=click1.dpi_scale,
        os_platform=click1.os_platform,
        task_instruction=click1.task_instruction,
        subgoal_instruction=click1.subgoal_instruction or dbl.subgoal_instruction,
        cursor_pre_xy=click1.cursor_pre_xy,
        action_kind=2,  # double_click
        target_xy=dbl.target_xy,
        drag_trajectory_xy=click1.drag_trajectory_xy,
        scroll_delta=click1.scroll_delta,
        hotkey_ids=click1.hotkey_ids,
        typed_text=click1.typed_text,
        pixel_diff_ratio=click1.pixel_diff_ratio,
        image_bytes=click1.image_bytes,
        image_tensor=click1.image_tensor,
        is_recovery_step=bool(click1.is_recovery_step or dbl.is_recovery_step),
        task_success=bool(click1.task_success and dbl.task_success),
    )


def _reindex_episode(steps: List[LeRobotV3TrajectoryEpisode]) -> List[LeRobotV3TrajectoryEpisode]:
    out: List[LeRobotV3TrajectoryEpisode] = []
    for new_idx, s in enumerate(steps):
        out.append(
            LeRobotV3TrajectoryEpisode(
                episode_id=s.episode_id,
                step_index=new_idx,
                video_frame_index=s.video_frame_index,
                frame_present_ns=s.frame_present_ns,
                frame_verified_ns=s.frame_verified_ns,
                action_event_ns=s.action_event_ns,
                screen_width=s.screen_width,
                screen_height=s.screen_height,
                dpi_scale=s.dpi_scale,
                os_platform=s.os_platform,
                task_instruction=s.task_instruction,
                subgoal_instruction=s.subgoal_instruction,
                cursor_pre_xy=s.cursor_pre_xy,
                action_kind=s.action_kind,
                target_xy=s.target_xy,
                drag_trajectory_xy=s.drag_trajectory_xy,
                scroll_delta=s.scroll_delta,
                hotkey_ids=s.hotkey_ids,
                typed_text=s.typed_text,
                pixel_diff_ratio=s.pixel_diff_ratio,
                image_bytes=s.image_bytes,
                image_tensor=s.image_tensor,
                is_recovery_step=s.is_recovery_step,
                task_success=s.task_success,
            )
        )
    return out


def clean_episode(
    raw_steps: List[LeRobotV3TrajectoryEpisode],
    *,
    double_click_gap_ns: int = 500_000_000,
    double_click_max_px: float = 4.0,
    key_repeat_gap_ns: int = 600_000_000,
) -> Tuple[List[LeRobotV3TrajectoryEpisode], Dict[str, int]]:
    """Clean one chronological episode and return ``(cleaned_steps, stats)``."""
    steps = sorted(raw_steps, key=lambda s: int(s.step_index))
    stats = {
        "raw_steps": len(steps),
        "merged_left_into_double_click": 0,
        "dropped_win_key_repeats": 0,
        "drag_zero_pre_dist": 0,
        "drag_zero_pre_dist_with_prior_move": 0,
        "clipped_scrolls": 0,
        "vk_ge_128_hotkeys": 0,
        "has_stop": int(any(int(s.action_kind) == 9 for s in steps)),
    }
    if not steps:
        return [], stats

    cleaned: List[LeRobotV3TrajectoryEpisode] = []
    i = 0
    while i < len(steps):
        cur = steps[i]
        # 1. Merge redundant left_click immediately preceding double_click.
        if (
            int(cur.action_kind) == 0
            and i + 1 < len(steps)
            and int(steps[i + 1].action_kind) == 2
        ):
            nxt = steps[i + 1]
            dt = int(nxt.action_event_ns) - int(cur.action_event_ns)
            dist = _px_dist(cur.target_xy, nxt.target_xy, cur.screen_width, cur.screen_height)
            if 0 <= dt <= double_click_gap_ns and dist <= double_click_max_px:
                cleaned.append(_upgrade_click_to_double_click(cur, nxt))
                stats["merged_left_into_double_click"] += 1
                i += 2
                continue

        # 2. Collapse consecutive win / ctrl+win OS key-repeat spam.
        if int(cur.action_kind) == 6 and cleaned and int(cleaned[-1].action_kind) == 6:
            cur_lbl = (cur.typed_text or "").strip().lower()
            prev_lbl = (cleaned[-1].typed_text or "").strip().lower()
            dt = int(cur.action_event_ns) - int(cleaned[-1].action_event_ns)
            if cur_lbl == prev_lbl and cur_lbl in _REPEAT_HOTKEYS and 0 <= dt <= key_repeat_gap_ns:
                stats["dropped_win_key_repeats"] += 1
                i += 1
                continue

        cleaned.append(cur)
        i += 1

    # 3. Audit remaining statistics on cleaned steps (without inventing synthetic data).
    for idx, s in enumerate(cleaned):
        ak = int(s.action_kind)
        if ak == 4:
            traj = list(s.drag_trajectory_xy or ())
            if traj and len(traj[0]) >= 2:
                dist = _px_dist(s.cursor_pre_xy, traj[0], s.screen_width, s.screen_height)
                if dist <= 1e-3:
                    stats["drag_zero_pre_dist"] += 1
                    if idx > 0 and int(cleaned[idx - 1].action_kind) == 3:
                        prev_dist = _px_dist(cleaned[idx - 1].target_xy, traj[0], s.screen_width, s.screen_height)
                        if prev_dist > 1.0:
                            stats["drag_zero_pre_dist_with_prior_move"] += 1
        elif ak == 5:
            sd = s.scroll_delta or (0.0, 0.0)
            if abs(float(sd[0])) >= 10.0 or abs(float(sd[1])) >= 10.0:
                stats["clipped_scrolls"] += 1
        elif ak == 6:
            hids = list(s.hotkey_ids or ())
            if hids and int(hids[0]) >= 128:
                stats["vk_ge_128_hotkeys"] += 1

    cleaned = _reindex_episode(cleaned)
    stats["cleaned_steps"] = len(cleaned)
    return cleaned, stats


def _copy_or_hardlink_tree(src: Path, dst: Path) -> None:
    if not src.is_dir():
        return
    for root, _, files in os.walk(src):
        rel = Path(root).relative_to(src)
        target_dir = dst / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in files:
            s_file = Path(root) / fname
            d_file = target_dir / fname
            if d_file.exists():
                continue
            try:
                os.link(s_file, d_file)
            except OSError:
                shutil.copy2(s_file, d_file)


def _compute_dhash64_rgb(arr_rgb: Any) -> int:
    from PIL import Image

    gray = Image.fromarray(arr_rgb, mode="RGB").convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    flat_fn = getattr(gray, "get_flattened_data", None)
    px = list(flat_fn() if flat_fn is not None else gray.getdata())
    bits = 0
    for row in range(8):
        base = row * 9
        for col in range(8):
            if px[base + col] > px[base + col + 1]:
                bits |= 1 << (row * 8 + col)
    return bits


def check_showdown_video_overlap(
    episode_dirs: Sequence[Path],
    showdown_dir: Path,
) -> Dict[str, Any]:
    """Compare sampled video frames against Showdown-557 using exact SHA-256 & 64-bit dHash."""
    if not showdown_dir.is_dir():
        return {"checked": False, "reason": f"showdown_dir_missing:{showdown_dir}"}
    try:
        import cv2  # type: ignore[import-not-found]
        from PIL import Image
    except ImportError as exc:
        return {"checked": False, "reason": f"dependency_missing:{exc}"}

    sd_hashes: set[str] = set()
    sd_dhashes: set[int] = set()
    for img_path in sorted(showdown_dir.rglob("*")):
        if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            continue
        raw = img_path.read_bytes()
        sd_hashes.add(hashlib.sha256(raw).hexdigest())
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            gray = rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
            flat_fn = getattr(gray, "get_flattened_data", None)
            px = list(flat_fn() if flat_fn is not None else gray.getdata())
            bits = 0
            for row in range(8):
                base = row * 9
                for col in range(8):
                    if px[base + col] > px[base + col + 1]:
                        bits |= 1 << (row * 8 + col)
            sd_dhashes.add(bits)

    exact_matches = 0
    dhash_matches = 0
    frames_checked = 0
    for ep_dir in episode_dirs:
        vids = sorted((ep_dir / "videos").rglob("*.mp4")) if (ep_dir / "videos").is_dir() else []
        for vid in vids:
            cap = cv2.VideoCapture(str(vid))
            frame_idx = 0
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                # Check first frame and every 10th frame to keep CPU check fast.
                if frame_idx == 0 or frame_idx % 10 == 0:
                    frames_checked += 1
                    rgb_arr = frame_bgr[:, :, ::-1]
                    dh = _compute_dhash64_rgb(rgb_arr)
                    if dh in sd_dhashes:
                        dhash_matches += 1
                    ok_enc, enc = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    if ok_enc and hashlib.sha256(enc.tobytes()).hexdigest() in sd_hashes:
                        exact_matches += 1
                frame_idx += 1
            cap.release()

    return {
        "checked": True,
        "showdown_images": len(sd_hashes),
        "video_frames_checked": frames_checked,
        "exact_sha256_matches": exact_matches,
        "exact_dhash64_matches": dhash_matches,
    }


def _write_cleaned_parquet_preserving_schema(
    src_ep_dir: Path,
    dst_ep_dir: Path,
    *,
    double_click_gap_ns: int = 500_000_000,
    double_click_max_px: float = 4.0,
    key_repeat_gap_ns: int = 600_000_000,
) -> Dict[str, int]:
    """Rewrite shard rows preserving ``video_relpath`` and all original schema columns."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet_files = sorted((src_ep_dir / "data").rglob("*.parquet"))
    jsonl_files = sorted((src_ep_dir / "data").rglob("*.jsonl")) if not parquet_files else []
    src_rows: List[Dict[str, Any]] = []
    out_rel = Path("data/chunk-000/file-000.parquet")
    if parquet_files:
        out_rel = parquet_files[0].relative_to(src_ep_dir)
        for pf in parquet_files:
            src_rows.extend(pq.read_table(pf).to_pylist())
    elif jsonl_files:
        out_rel = jsonl_files[0].relative_to(src_ep_dir)
        for jf in jsonl_files:
            with jf.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        src_rows.append(json.loads(line))
    else:
        return {}

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in src_rows:
        grouped.setdefault(str(row.get("episode_id") or "default"), []).append(row)

    stats: Counter[str] = Counter()
    cleaned_rows: List[Dict[str, Any]] = []
    for _, raw_ep_rows in grouped.items():
        ep_rows = sorted(raw_ep_rows, key=lambda r: int(r.get("step_index", 0)))
        stats["raw_steps"] += len(ep_rows)
        kept: List[Dict[str, Any]] = []
        i = 0
        while i < len(ep_rows):
            cur = dict(ep_rows[i])
            if (
                int(cur.get("action_kind", -1)) == 0
                and i + 1 < len(ep_rows)
                and int(ep_rows[i + 1].get("action_kind", -1)) == 2
            ):
                nxt = ep_rows[i + 1]
                dt = int(nxt.get("action_event_ns", 0)) - int(cur.get("action_event_ns", 0))
                dist = _px_dist(
                    cur.get("target_xy") or (0.0, 0.0),
                    nxt.get("target_xy") or (0.0, 0.0),
                    int(cur.get("screen_width", 1)),
                    int(cur.get("screen_height", 1)),
                )
                if 0 <= dt <= double_click_gap_ns and dist <= double_click_max_px:
                    cur["action_kind"] = 2
                    cur["target_xy"] = nxt.get("target_xy")
                    if not cur.get("subgoal_instruction"):
                        cur["subgoal_instruction"] = nxt.get("subgoal_instruction", "")
                    cur["is_recovery_step"] = bool(cur.get("is_recovery_step") or nxt.get("is_recovery_step"))
                    cur["task_success"] = bool(cur.get("task_success", True) and nxt.get("task_success", True))
                    kept.append(cur)
                    stats["merged_left_into_double_click"] += 1
                    i += 2
                    continue

            if int(cur.get("action_kind", -1)) == 6 and kept and int(kept[-1].get("action_kind", -1)) == 6:
                cur_lbl = str(cur.get("typed_text") or "").strip().lower()
                prev_lbl = str(kept[-1].get("typed_text") or "").strip().lower()
                dt = int(cur.get("action_event_ns", 0)) - int(kept[-1].get("action_event_ns", 0))
                if cur_lbl == prev_lbl and cur_lbl in _REPEAT_HOTKEYS and 0 <= dt <= key_repeat_gap_ns:
                    stats["dropped_win_key_repeats"] += 1
                    i += 1
                    continue

            kept.append(cur)
            i += 1

        for new_idx, row in enumerate(kept):
            row["step_index"] = new_idx
            ak = int(row.get("action_kind", -1))
            if ak == 4:
                traj = list(row.get("drag_trajectory_xy") or ())
                if traj and len(traj[0]) >= 2:
                    dist = _px_dist(
                        row.get("cursor_pre_xy") or (0.0, 0.0),
                        traj[0],
                        int(row.get("screen_width", 1)),
                        int(row.get("screen_height", 1)),
                    )
                    if dist <= 1e-3:
                        stats["drag_zero_pre_dist"] += 1
                        if new_idx > 0 and int(kept[new_idx - 1].get("action_kind", -1)) == 3:
                            prev_dist = _px_dist(
                                kept[new_idx - 1].get("target_xy") or (0.0, 0.0),
                                traj[0],
                                int(row.get("screen_width", 1)),
                                int(row.get("screen_height", 1)),
                            )
                            if prev_dist > 1.0:
                                stats["drag_zero_pre_dist_with_prior_move"] += 1
            elif ak == 5:
                sd = row.get("scroll_delta") or (0.0, 0.0)
                if abs(float(sd[0])) >= 10.0 or abs(float(sd[1])) >= 10.0:
                    stats["clipped_scrolls"] += 1
            elif ak == 6:
                hids = list(row.get("hotkey_ids") or ())
                if hids and int(hids[0]) >= 128:
                    stats["vk_ge_128_hotkeys"] += 1
        if any(int(r.get("action_kind", -1)) == 9 for r in kept):
            stats["has_stop"] += 1
        stats["cleaned_steps"] += len(kept)
        cleaned_rows.extend(kept)

    out_path = dst_ep_dir / out_rel
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if parquet_files:
        pq.write_table(pa.Table.from_pylist(cleaned_rows), out_path)
    else:
        with out_path.open("w", encoding="utf-8") as fh:
            for row in cleaned_rows:
                fh.write(json.dumps(row) + "\n")
    return dict(stats)


def audit_and_clean_corpus(
    input_root: Path,
    *,
    output_dir: Optional[Path] = None,
    include_demos: bool = True,
    include_win11: bool = True,
    check_showdown: bool = False,
    showdown_dir: Path = Path("data/showdown-clicks-dev"),
) -> Dict[str, Any]:
    """Audit (and optionally write a cleaned copy of) all matched episode dirs."""
    if output_dir is not None and output_dir.resolve() == input_root.resolve():
        raise ValueError("output_dir must differ from input_root (never overwrite raw recordings in place)")

    ep_dirs = discover_corpus_dirs(
        input_root,
        include_demos=include_demos,
        include_win11=include_win11,
    )
    totals: Counter[str] = Counter()
    raw_actions: Counter[str] = Counter()
    clean_actions: Counter[str] = Counter()
    resolutions: Counter[str] = Counter()
    dpi_scales: Counter[str] = Counter()
    episode_reports: List[Dict[str, Any]] = []

    for ep_dir in ep_dirs:
        episodes = load_lerobot_v3_shards(ep_dir, decode_video_frames=False, require_decoded_frames=False)
        cleaned_eps: List[List[LeRobotV3TrajectoryEpisode]] = []
        ep_stats_sum: Counter[str] = Counter()
        for ep in episodes:
            for s in ep:
                ak = int(s.action_kind)
                raw_actions[ACTION_VOCAB_10[ak] if 0 <= ak < len(ACTION_VOCAB_10) else str(ak)] += 1
                resolutions[f"{s.screen_width}x{s.screen_height}"] += 1
                dpi_scales[f"{float(s.dpi_scale):.2f}"] += 1
            cleaned, st = clean_episode(ep)
            for s in cleaned:
                ak = int(s.action_kind)
                clean_actions[ACTION_VOCAB_10[ak] if 0 <= ak < len(ACTION_VOCAB_10) else str(ak)] += 1
            ep_stats_sum.update(st)
            totals.update(st)
            cleaned_eps.append(cleaned)

        episode_reports.append({"dir": ep_dir.name, "episodes": len(episodes), **dict(ep_stats_sum)})

        if output_dir is not None and cleaned_eps:
            dst_dir = output_dir / ep_dir.name
            dst_dir.mkdir(parents=True, exist_ok=True)
            _write_cleaned_parquet_preserving_schema(ep_dir, dst_dir)
            _copy_or_hardlink_tree(ep_dir / "videos", dst_dir / "videos")
            manifest_src = ep_dir / "meta" / "recording_manifest.json"
            if manifest_src.is_file():
                meta_dst = dst_dir / "meta"
                meta_dst.mkdir(parents=True, exist_ok=True)
                manifest = json.loads(manifest_src.read_text(encoding="utf-8"))
                manifest["offline_cleaned"] = True
                manifest["offline_clean_stats"] = dict(ep_stats_sum)
                (meta_dst / "recording_manifest.json").write_text(
                    json.dumps(manifest, indent=2), encoding="utf-8"
                )

    report: Dict[str, Any] = {
        "input_root": str(input_root),
        "output_dir": str(output_dir) if output_dir is not None else None,
        "episode_dirs": len(ep_dirs),
        "totals": dict(totals),
        "raw_action_counts": dict(sorted(raw_actions.items())),
        "clean_action_counts": dict(sorted(clean_actions.items())),
        "resolutions": dict(resolutions.most_common()),
        "dpi_scales": dict(dpi_scales.most_common()),
        "episodes_with_changes": [
            r
            for r in episode_reports
            if r.get("merged_left_into_double_click", 0) > 0 or r.get("dropped_win_key_repeats", 0) > 0
        ],
    }
    if check_showdown:
        report["showdown_overlap"] = check_showdown_video_overlap(ep_dirs, showdown_dir)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Audit and optionally write a cleaned copy of Windows LeRobot v3 demos.")
    parser.add_argument("--input-root", type=Path, default=Path("runs/recordings"))
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional destination for cleaned copy (read-only if omitted)")
    parser.add_argument("--output-report", type=Path, default=Path("benchmarks/results/windows_corpus_audit.json"))
    parser.add_argument("--no-demos", action="store_true", help="Exclude demo_10..99 directories")
    parser.add_argument("--no-win11", action="store_true", help="Exclude win11_* directories")
    parser.add_argument("--check-showdown", action="store_true", help="Decode video frames and check SHA-256/dHash overlap vs Showdown-557")
    parser.add_argument("--showdown-dir", type=Path, default=Path("data/showdown-clicks-dev"))
    args = parser.parse_args(argv)

    report = audit_and_clean_corpus(
        args.input_root,
        output_dir=args.output_dir,
        include_demos=not args.no_demos,
        include_win11=not args.no_win11,
        check_showdown=bool(args.check_showdown),
        showdown_dir=args.showdown_dir,
    )
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "episode_dirs": report["episode_dirs"],
        "totals": report["totals"],
        "resolutions": report["resolutions"],
        "dpi_scales": report["dpi_scales"],
        "showdown_overlap": report.get("showdown_overlap"),
        "report_path": str(args.output_report),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
