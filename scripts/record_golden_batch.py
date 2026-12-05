"""Interactive 500-episode Golden Windows demonstration sprint runner.

Launches `avcs.data.native_recorder --record --minimize-terminal --fps 240` across
curated, single-app and cross-app Windows tasks covering all 10 primitives
(including `right_click`, `drag_start`, `double_click`, `scroll`, `hotkey`,
`type_text`, `wait`, and `stop` via Ctrl+Shift+F12), then audits `<5 ms` sync /
`<2%` CPU and exports strictly passing episodes into `runs/golden_corpus_verified`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class GoldenTask:
    day: int
    index: int
    slug: str
    category: str
    focus_primitives: tuple[str, ...]
    instruction: str
    duration_s: float = 25.0

    @property
    def shard_name(self) -> str:
        return f"golden_d{self.day}_{self.index:03d}_{self.slug}"


_FOLDERS = ("Desktop", "Documents", "Downloads", "Pictures", "Music")
_SEARCH_TERMS = (
    "weather today",
    "python docs",
    "wikipedia alan turing",
    "time in tokyo",
    "markdown syntax guide",
)
_TYPED_PHRASES = (
    "Meeting notes at 10am",
    "Project milestone checklist",
    "Daily budget review 2026",
    "Action items for release",
    "Quick summary draft",
)
_SETTINGS_PAGES = (
    "Display",
    "Sound",
    "Notifications",
    "Bluetooth & devices",
    "Personalization",
)
_WINDOW_APPS = ("Notepad", "Calculator", "File Explorer", "Paint", "Windows Settings")
_CROSS_APP_MODES = (
    "use Alt+Tab and right-click the center canvas",
    "click its taskbar icon and open the context menu",
    "bring it to focus, pause 1s, and right-click the toolbar",
    "switch with Alt+Tab, inspect menu options, and press Esc",
)


def build_sprint_tasks(days: int = 5, tasks_per_day: int = 100) -> List[GoldenTask]:
    """Builds a deterministic 500-task schedule (5 days x 100 tasks/day)."""
    tasks: List[GoldenTask] = []
    for day in range(1, days + 1):
        slot = 0
        for cycle in range(20):
            # Vary targets and action sequences deterministically across the sprint.
            idx_num = (day - 1) * 20 + cycle + 1
            folder = _FOLDERS[(day + cycle) % len(_FOLDERS)]
            alt_folder = _FOLDERS[(day + cycle + 2) % len(_FOLDERS)]
            query = f"{_SEARCH_TERMS[(cycle + day) % len(_SEARCH_TERMS)]} part {idx_num:03d}"
            phrase = f"{_TYPED_PHRASES[(cycle + day) % len(_TYPED_PHRASES)]} #{idx_num:03d}"
            setting = _SETTINGS_PAGES[(cycle + day) % len(_SETTINGS_PAGES)]
            calc_expr = f"{10 + idx_num} + {5 + cycle} ="
            app_a = "Windows Settings" if idx_num % 2 else "Calculator"
            app_b = _WINDOW_APPS[(cycle + day + 1 + (cycle // 5)) % len(_WINDOW_APPS)]
            if app_b == app_a:
                app_b = _WINDOW_APPS[(cycle + day + 2) % len(_WINDOW_APPS)]
            cross_mode = _CROSS_APP_MODES[(cycle // 5 + day) % len(_CROSS_APP_MODES)]

            if app_a == "Windows Settings":
                settings_task = (
                    "settings",
                    ("left_click", "scroll", "wait", "stop"),
                    f"Open Windows Settings, visit the {setting} page, scroll through its visible options without changing system settings, go back once, and press Ctrl+Shift+F12",
                )
            else:
                settings_task = (
                    "calculator",
                    ("left_click", "type_text", "hotkey", "stop"),
                    f"Open Calculator, enter {calc_expr}, check the displayed result, clear the calculator, and press Ctrl+Shift+F12",
                )

            block = [
                (
                    "explorer",
                    ("mouse_move", "double_click", "right_click", "drag_start", "stop"),
                    f"In File Explorer, move the pointer over {folder} and pause, open it, right-click a visible item to show its menu, dismiss with Esc, and drag a visible item toward {alt_folder} only if one is present; stop with Ctrl+Shift+F12",
                ),
                (
                    "browser",
                    ("left_click", "type_text", "scroll", "hotkey", "stop"),
                    f"Focus the browser, press Ctrl+L, type '{query}', press Enter, scroll down the results page, click the first result, and press Ctrl+Shift+F12",
                ),
                (
                    "editor",
                    ("left_click", "type_text", "drag_start", "hotkey", "stop"),
                    f"Open Notepad, type '{phrase}', drag-select the typed words with the mouse, press Ctrl+C then Ctrl+V on a new line, and press Ctrl+Shift+F12",
                ),
                settings_task,
                (
                    "cross_app",
                    ("left_click", "right_click", "hotkey", "wait", "stop"),
                    f"Run step {idx_num:03d}: switch from {app_a} to {app_b}, {cross_mode}, and press Ctrl+Shift+F12",
                ),
            ]
            for category, prims, instr in block:
                slot += 1
                if slot > tasks_per_day:
                    break
                tasks.append(
                    GoldenTask(
                        day=day,
                        index=slot,
                        slug=category,
                        category=category,
                        focus_primitives=prims,
                        instruction=instr,
                        duration_s=25.0,
                    )
                )
            if slot >= tasks_per_day:
                break
    return tasks


def get_day_tasks(day: int) -> List[GoldenTask]:
    if not 1 <= day <= 5:
        raise ValueError(f"day must be between 1 and 5, got {day}")
    return [t for t in build_sprint_tasks() if t.day == day]


def _default_input(prompt: str) -> str:
    return input(prompt)


def _recording_complete(output_dir: Path) -> bool:
    """Only resume shards with both a nonempty data file and a valid manifest."""
    manifest_path = output_dir / "meta" / "recording_manifest.json"
    data_dir = output_dir / "data"
    if not manifest_path.is_file() or not data_dir.is_dir():
        return False
    if not any(data_dir.rglob("*.parquet")):
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    records = manifest.get("episode_records")
    candidates = records if isinstance(records, list) and records else [manifest]
    try:
        return len(candidates) == 1 and bool(candidates[0].get("episode_id")) and int(
            candidates[0].get("cleaned_step_count", 0)
        ) > 0
    except (AttributeError, TypeError, ValueError):
        return False


def _strict_episode_pass(report: Dict[str, Any]) -> bool:
    """Require sync/trajectory QA plus reliable, in-budget recorder CPU evidence."""
    episodes = report.get("episodes", [])
    if (
        len(episodes) != 1
        or report.get("total_episodes") != 1
        or report.get("passing_episodes") != 1
        or not episodes[0].get("passed")
    ):
        return False
    episode = episodes[0]
    return (
        episode.get("cpu_metric_reliable") is True
        and episode.get("cpu_within_budget") is True
        and not report.get("corrupted_or_unreadable_shards")
        and not report.get("duplicate_episode_ids")
    )


def run_batch(
    *,
    day: int = 1,
    start: int = 1,
    count: int = 100,
    duration: float = 25.0,
    fps: float = 240.0,
    corpus_root: str | Path = "runs/recordings",
    export_dest: str | Path = "runs/golden_corpus_verified",
    audit_every: int = 5,
    auto_export: bool = False,
    overwrite_export: bool = False,
    minimize_terminal: bool = True,
    resume: bool = True,
    python_exe: str = sys.executable,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    auditor: Optional[Callable[..., Dict[str, Any]]] = None,
    input_fn: Callable[[str], str] = _default_input,
) -> dict:
    """Record a batch, count only strict QA passes, and preserve existing verified data."""
    if start < 1:
        raise ValueError("start must be >= 1")
    if count < 1:
        raise ValueError("count must be >= 1")
    if duration <= 0 or fps <= 0:
        raise ValueError("duration and fps must be positive")
    if audit_every < 0:
        raise ValueError("audit_every must be >= 0")
    if overwrite_export and not auto_export:
        raise ValueError("overwrite_export requires auto_export=True")

    if auditor is None:
        from avcs.data.native_recorder import audit_recording_corpus

        auditor = audit_recording_corpus

    all_day = get_day_tasks(day)
    end_idx = min(len(all_day), start + count - 1)
    selected = [t for t in all_day if start <= t.index <= end_idx]
    repo_root = Path(__file__).resolve().parents[1]
    root_path = Path(corpus_root)
    if not root_path.is_absolute():
        root_path = repo_root / root_path
    dest_path = Path(export_dest)
    if not dest_path.is_absolute():
        dest_path = repo_root / dest_path
    root_path.mkdir(parents=True, exist_ok=True)

    attempted = 0
    recorded_ok = 0
    passed = 0
    failed = 0
    skipped = 0
    stopped = False

    for task in selected:
        out_dir = root_path / task.shard_name
        if out_dir.exists():
            if resume and _recording_complete(out_dir):
                skipped += 1
                print(f"[SKIP complete] Day {task.day} #{task.index:03d} -> {out_dir}")
                continue
            raise FileExistsError(
                f"Recording path already exists but is incomplete or resume is disabled: {out_dir}. "
                "Inspect or move it before retrying; the runner will not append to or overwrite it."
            )

        print(
            f"\n[Day {task.day} | Task {task.index:03d}/100 | {task.category}] "
            f"Focus: {', '.join(task.focus_primitives)}"
        )
        print(f"  Goal: {task.instruction}")
        print(f"  Output: {out_dir}")
        try:
            ans = input_fn("Press Enter to START recording ('s' to skip, 'q' to stop batch): ").strip().lower()
        except EOFError:
            ans = "q"
        if ans == "q":
            stopped = True
            break
        if ans == "s":
            skipped += 1
            continue

        cmd = [
            python_exe,
            "-m",
            "avcs.data.native_recorder",
            "--record",
            "--fps",
            str(fps),
            "--duration",
            str(duration),
            "--task",
            task.instruction,
            "--output",
            str(out_dir),
        ]
        if minimize_terminal:
            cmd.append("--minimize-terminal")

        attempted += 1
        try:
            proc = runner(cmd, check=False, cwd=str(repo_root))
            command_ok = getattr(proc, "returncode", 1) == 0
        except OSError as exc:
            command_ok = False
            print(f"[RECORDER ERROR] {exc}")

        if command_ok:
            recorded_ok += 1
        try:
            qa = auditor(out_dir, min_primitive_count=0)
            if command_ok and _strict_episode_pass(qa):
                passed += 1
                print(f"[QA PASS] Day {task.day} #{task.index:03d}: strict sync + reliable CPU evidence")
            else:
                failed += 1
                print(
                    f"[QA FAIL] Day {task.day} #{task.index:03d}: "
                    f"episodes={qa.get('total_episodes', 0)}, "
                    f"sync_pass={qa.get('passing_episodes', 0)}, "
                    f"cpu={qa.get('cpu_audit', {}).get('max_cpu_overhead_pct_observed')}%"
                )
        except Exception as exc:
            failed += 1
            print(f"[QA ERROR] Day {task.day} #{task.index:03d}: {type(exc).__name__}: {exc}")

        if not command_ok:
            print(
                "[WARN] Recorder process did not exit successfully. Its output is preserved for inspection."
            )

        if audit_every > 0 and (attempted % audit_every == 0):
            print("\n--- Running Corpus Sync & CPU Audit ---")
            try:
                report = auditor(root_path, min_primitive_count=10)
                print(
                    f"Corpus audit: episodes={report.get('total_episodes', 0)}, "
                    f"sync_pass={report.get('passing_episodes', 0)}, "
                    f"cpu_within_budget={report.get('cpu_audit', {}).get('within_budget')}"
                )
            except Exception as exc:
                print(f"[AUDIT ERROR] {type(exc).__name__}: {exc}")

    if auto_export and attempted > 0:
        print("\n--- Export requested: checking strict corpus eligibility ---")
        try:
            report = auditor(root_path, min_primitive_count=10)
            sync_passes = [ep for ep in report.get("episodes", []) if ep.get("passed")]
            cpu_ready = all(
                ep.get("cpu_metric_reliable") is True and ep.get("cpu_within_budget") is True
                for ep in sync_passes
            )
            if not sync_passes or not cpu_ready:
                print("[EXPORT SKIPPED] Passing episodes lack reliable in-budget CPU evidence.")
            else:
                cmd = [
                    python_exe,
                    "-m",
                    "avcs.data.native_recorder",
                    "--export-passing-corpus",
                    "--corpus-root",
                    str(root_path),
                    "--export-dest",
                    str(dest_path),
                ]
                if overwrite_export:
                    cmd.append("--overwrite")
                print("\n--- Exporting eligible corpus (existing destination is protected) ---")
                proc = runner(cmd, check=False, cwd=str(repo_root))
                if getattr(proc, "returncode", 1) != 0:
                    print("[EXPORT FAILED] Destination preserved; see recorder CLI error above.")
        except Exception as exc:
            print(f"[EXPORT ERROR] {type(exc).__name__}: {exc}")

    final_report: Dict[str, Any] = {}
    try:
        final_report = auditor(root_path, min_primitive_count=10)
    except Exception as exc:
        print(f"[FINAL AUDIT ERROR] {type(exc).__name__}: {exc}")

    return {
        "day": day,
        "attempted": attempted,
        "recorded_ok": recorded_ok,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "stopped": stopped,
        "corpus_episodes": int(final_report.get("total_episodes", 0)),
        "corpus_qa_passed": int(final_report.get("passing_episodes", 0)),
        "corpus_cpu_within_budget": final_report.get("cpu_audit", {}).get("within_budget"),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="5-Day / 500-Episode Golden Windows Recording Sprint Runner")
    parser.add_argument("--day", type=int, default=1, choices=[1, 2, 3, 4, 5], help="Sprint day (1..5, 100 tasks each)")
    parser.add_argument("--start", type=int, default=1, help="1-based task index within the day (default: 1)")
    parser.add_argument("--count", type=int, default=100, help="Number of tasks to run in this session (default: 100)")
    parser.add_argument("--duration", type=float, default=25.0, help="Seconds per recording before auto-stop (default: 25)")
    parser.add_argument("--fps", type=float, default=240.0, help="WGC target polling FPS (default: 240)")
    parser.add_argument("--corpus-root", type=str, default="runs/recordings", help="Recording output root")
    parser.add_argument("--export-dest", type=str, default="runs/golden_corpus_verified", help="Verified export dir")
    parser.add_argument("--audit-every", type=int, default=5, help="Run --audit-corpus every N recordings (default: 5)")
    parser.add_argument(
        "--export-after-batch", action="store_true",
        help="Export only after a strict audit; existing destination is never replaced by default",
    )
    parser.add_argument(
        "--overwrite-export", action="store_true",
        help="Explicitly replace an existing export destination (rebuilds it from the full corpus root)",
    )
    parser.add_argument("--no-minimize", action="store_true", help="Do not minimize terminal before recording")
    parser.add_argument("--no-resume", action="store_true", help="Refuse to skip existing complete shards; never overwrites them")
    parser.add_argument("--list", action="store_true", help="Print the selected tasks and exit without recording")
    args = parser.parse_args(argv)

    if args.start < 1 or args.count < 1:
        parser.error("--start and --count must be positive integers")
    if args.overwrite_export and not args.export_after_batch:
        parser.error("--overwrite-export requires --export-after-batch")

    if args.list:
        tasks = [
            t for t in get_day_tasks(args.day)
            if args.start <= t.index <= args.start + args.count - 1
        ]
        for t in tasks:
            print(f"Day {t.day} #{t.index:03d} [{t.category:13s}] ({', '.join(t.focus_primitives)}) -> {t.instruction}")
        return

    summary = run_batch(
        day=args.day,
        start=args.start,
        count=args.count,
        duration=args.duration,
        fps=args.fps,
        corpus_root=args.corpus_root,
        export_dest=args.export_dest,
        audit_every=args.audit_every,
        auto_export=args.export_after_batch,
        overwrite_export=args.overwrite_export,
        minimize_terminal=not args.no_minimize,
        resume=not args.no_resume,
    )
    print(f"\nBatch complete: {summary}")


if __name__ == "__main__":
    main()
