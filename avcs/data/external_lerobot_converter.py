"""CPU-Only Commercial-Safe Multi-Step Converter (AgentNet MIT / FigmaTrace CC BY 4.0 -> LeRobot v3.0).

Converts external desktop/design multi-step trajectories into canonical
`LeRobotV3TrajectoryEpisode` Parquet+MP4 shards with:
- Explicit commercial license allow-list (`mit`, `cc-by-4.0`, `apache-2.0`)
- ContaminationFirewall check against `showdown-clicks-dev`
- Canonical 10-action AVCS mapping (`ACTION_VOCAB_10`)
- Strictly causal & QADoctor-verified timestamps (`<= 25 ms` sync budget)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from avcs.data.lerobot_v3 import (
    LeRobotV3TrajectoryEpisode,
    QADoctor,
    save_lerobot_v3_shards,
)
from avcs.data.prepare_vla_dataset import ContaminationFirewall

ALLOWED_COMMERCIAL_LICENSES = frozenset({"mit", "cc-by-4.0", "apache-2.0", "cc-by"})

ACTION_NAME_TO_ID: Dict[str, int] = {
    "left_click": 0,
    "click": 0,
    "tap": 0,
    "right_click": 1,
    "double_click": 2,
    "dblclick": 2,
    "mouse_move": 3,
    "move": 3,
    "hover": 3,
    "drag": 4,
    "drag_start": 4,
    "left_click_drag": 4,
    "scroll": 5,
    "wheel": 5,
    "hotkey": 6,
    "press_key": 6,
    "key": 6,
    "type": 7,
    "type_text": 7,
    "write": 7,
    "wait": 8,
    "pause": 8,
    "stop": 9,
    "terminate": 9,
    "done": 9,
}


@dataclass(frozen=True)
class ConversionStats:
    source: str
    license_name: str
    episodes_written: int
    steps_written: int
    qa_pass_rate: float
    qa_p95_sync_ms: float
    output_dir: str


def _clamp_norm(val: float) -> float:
    if not math.isfinite(val):
        return 0.5
    return max(0.0, min(1.0, float(val)))


def _normalize_xy(raw_xy: Any, width: int, height: int) -> Tuple[float, float]:
    if not isinstance(raw_xy, (list, tuple)) or len(raw_xy) < 2:
        return (0.5, 0.5)
    x = float(raw_xy[0])
    y = float(raw_xy[1])
    if x > 1.0 or y > 1.0:
        x = x / float(max(1, width))
        y = y / float(max(1, height))
    return (_clamp_norm(x), _clamp_norm(y))


def _resolve_action_kind(raw_action: Any) -> int:
    if isinstance(raw_action, int) and 0 <= raw_action <= 9:
        return raw_action
    key = str(raw_action or "left_click").strip().lower().replace("-", "_").replace(" ", "_")
    return ACTION_NAME_TO_ID.get(key, 0)


def _interpolate_drag(start_xy: Tuple[float, float], end_xy: Tuple[float, float], n_pts: int = 16) -> List[Tuple[float, float]]:
    if n_pts <= 1:
        return [start_xy]
    pts: List[Tuple[float, float]] = []
    for idx in range(n_pts):
        t = idx / float(n_pts - 1)
        pts.append((
            _clamp_norm(start_xy[0] + t * (end_xy[0] - start_xy[0])),
            _clamp_norm(start_xy[1] + t * (end_xy[1] - start_xy[1])),
        ))
    return pts


def validate_commercial_license(license_name: str) -> str:
    norm = (license_name or "").strip().lower()
    if norm not in ALLOWED_COMMERCIAL_LICENSES:
        raise ValueError(
            f"Refusing dataset with non-commercial/unverified license '{license_name}'; "
            f"allowed: {sorted(ALLOWED_COMMERCIAL_LICENSES)}"
        )
    return norm


def convert_trajectory_records_to_episodes(
    records: Iterable[Dict[str, Any]],
    *,
    source: str,
    license_name: str,
    firewall: Optional[ContaminationFirewall] = None,
    max_episodes: Optional[int] = None,
) -> List[List[LeRobotV3TrajectoryEpisode]]:
    """Converts normalized external trajectory dicts into canonical `LeRobotV3TrajectoryEpisode` lists."""
    validate_commercial_license(license_name)
    src_tag = (source or "external").strip().lower()

    episodes: List[List[LeRobotV3TrajectoryEpisode]] = []
    for ep_idx, rec in enumerate(records):
        if max_episodes is not None and len(episodes) >= int(max_episodes):
            break
        ep_id = str(rec.get("episode_id") or f"{src_tag}_{ep_idx:05d}")
        goal = str(rec.get("task_instruction") or rec.get("instruction") or rec.get("goal") or "Complete desktop task").strip()
        raw_steps = rec.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            # Support flat single-step schema cleanly
            raw_steps = [rec]

        ep_steps: List[LeRobotV3TrajectoryEpisode] = []
        base_ns = 1_000_000_000 + ep_idx * 10_000_000_000
        prev_xy = (0.5, 0.5)

        for step_idx, st in enumerate(raw_steps):
            w = max(1, int(st.get("screen_width") or rec.get("screen_width") or 1280))
            h = max(1, int(st.get("screen_height") or rec.get("screen_height") or 800))
            img_path = st.get("image_path") or rec.get("image_path")
            img_bytes = st.get("image_bytes") or b""
            if isinstance(img_bytes, str):
                import base64

                img_bytes = base64.b64decode(img_bytes)
            if not img_bytes and img_path and Path(str(img_path)).is_file():
                img_bytes = Path(str(img_path)).read_bytes()

            if firewall is not None:
                firewall.verify_sample(
                    sample_id=f"{ep_id}_s{step_idx}",
                    image_path=str(img_path) if img_path else None,
                    image_bytes=img_bytes or None,
                )

            action_kind = _resolve_action_kind(st.get("action_kind") if "action_kind" in st else st.get("action"))
            target_xy = _normalize_xy(st.get("target_xy") or st.get("coordinate") or st.get("point"), w, h)
            cursor_pre_xy = (
                _normalize_xy(st.get("cursor_pre_xy"), w, h) if st.get("cursor_pre_xy") is not None else prev_xy
            )
            prev_xy = target_xy

            raw_drag = st.get("drag_trajectory_xy") or st.get("drag_trajectory") or []
            drag_traj = [_normalize_xy(pt, w, h) for pt in raw_drag] if raw_drag else []
            if action_kind == 4 and not drag_traj:
                end_xy = _normalize_xy(st.get("end_xy") or st.get("end_coordinate") or target_xy, w, h)
                drag_traj = _interpolate_drag(target_xy, end_xy)

            raw_scroll = st.get("scroll_delta") or (0.0, 0.0)
            scroll_delta = (
                (float(raw_scroll[0]), float(raw_scroll[1]))
                if isinstance(raw_scroll, (list, tuple)) and len(raw_scroll) >= 2
                else (0.0, float(raw_scroll) if isinstance(raw_scroll, (int, float)) else 0.0)
            )
            typed_text = str(st.get("typed_text") or st.get("text") or st.get("keys") or "")
            hotkey_ids = [int(k) for k in (st.get("hotkey_ids") or [])]

            frame_ns = base_ns + step_idx * 50_000_000
            ep_steps.append(
                LeRobotV3TrajectoryEpisode(
                    episode_id=ep_id,
                    step_index=step_idx,
                    video_frame_index=step_idx,
                    frame_present_ns=frame_ns,
                    frame_verified_ns=frame_ns,
                    action_event_ns=frame_ns + 3_000_000,
                    screen_width=w,
                    screen_height=h,
                    dpi_scale=float(st.get("dpi_scale") or 1.0),
                    os_platform=str(st.get("os_platform") or rec.get("os_platform") or "desktop"),
                    task_instruction=goal,
                    subgoal_instruction=(str(st["subgoal"]) if st.get("subgoal") else None),
                    cursor_pre_xy=cursor_pre_xy,
                    action_kind=action_kind,
                    target_xy=target_xy,
                    drag_trajectory_xy=drag_traj,
                    scroll_delta=scroll_delta,
                    hotkey_ids=hotkey_ids,
                    typed_text=typed_text,
                    pixel_diff_ratio=float(st.get("pixel_diff_ratio") or 0.05),
                    image_bytes=bytes(img_bytes),
                    task_success=bool(st.get("task_success", True)),
                )
            )
        if ep_steps:
            episodes.append(ep_steps)
    return episodes


def _iter_jsonl_or_json(input_path: Path) -> List[Dict[str, Any]]:
    if input_path.is_dir():
        files = sorted(list(input_path.rglob("*.jsonl")) + list(input_path.rglob("*.json")))
    else:
        files = [input_path]
    rows: List[Dict[str, Any]] = []
    for fp in files:
        text = fp.read_text(encoding="utf-8")
        if fp.suffix.lower() == ".jsonl":
            for line in text.splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        else:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                rows.extend(parsed)
            elif isinstance(parsed, dict):
                rows.extend(parsed.get("episodes") or parsed.get("rows") or [parsed])
    return rows


def convert_file_to_lerobot_v3(
    *,
    input_path: Union[str, Path],
    output_dir: Union[str, Path],
    source: str,
    license_name: str,
    held_out_csv: Optional[Union[str, Path]] = "data/showdown-clicks-dev/data.csv",
    max_episodes: Optional[int] = None,
    video_mp4: bool = True,
) -> ConversionStats:
    """End-to-end CPU conversion of JSON/JSONL trajectories -> verified LeRobot v3 shards."""
    src_path = Path(input_path)
    out_path = Path(output_dir)
    firewall = ContaminationFirewall(str(held_out_csv)) if held_out_csv else None
    records = _iter_jsonl_or_json(src_path)
    episodes = convert_trajectory_records_to_episodes(
        records,
        source=source,
        license_name=license_name,
        firewall=firewall,
        max_episodes=max_episodes,
    )
    if not episodes:
        raise ValueError(f"No valid episodes converted from {src_path}")

    qa = QADoctor.audit_dataset(episodes, max_p95_sync_error_ms=25.0)
    if qa["pass_rate"] < 1.0:
        raise RuntimeError(f"Converted dataset failed QADoctor gate: {qa}")

    save_lerobot_v3_shards(episodes, out_path, video_mp4=video_mp4)
    meta_dir = out_path / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "source": source,
        "license": validate_commercial_license(license_name),
        "episode_count": len(episodes),
        "step_count": sum(len(e) for e in episodes),
        "qa_report": qa,
    }
    (meta_dir / "external_source_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ConversionStats(
        source=source,
        license_name=meta["license"],
        episodes_written=len(episodes),
        steps_written=meta["step_count"],
        qa_pass_rate=float(qa["pass_rate"]),
        qa_p95_sync_ms=float(qa["p95_sync_error_ms"]),
        output_dir=str(out_path),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert commercial-safe AgentNet/FigmaTrace trajectories to LeRobot v3.0")
    parser.add_argument("--source", type=str, required=True, choices=["agentnet", "figmatrace"])
    parser.add_argument("--license", type=str, required=True, help="Explicit dataset license (mit, cc-by-4.0, apache-2.0)")
    parser.add_argument("--input", type=str, required=True, help="Input JSON/JSONL file or directory")
    parser.add_argument("--output", type=str, required=True, help="Output LeRobot v3.0 root directory")
    parser.add_argument("--held-out-csv", type=str, default="data/showdown-clicks-dev/data.csv")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    stats = convert_file_to_lerobot_v3(
        input_path=args.input,
        output_dir=args.output,
        source=args.source,
        license_name=args.license,
        held_out_csv=args.held_out_csv,
        max_episodes=args.max_episodes,
        video_mp4=not args.no_video,
    )
    print(json.dumps(stats.__dict__, indent=2))


if __name__ == "__main__":
    main()
