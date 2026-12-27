"""Local human recording queue and separate, foreground-only input test."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
import tkinter as tk
from tkinter import ttk, messagebox
import uuid

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "runs/golden500_manual/ALL_500_TASKS.txt"
RECORDINGS = ROOT / "runs/recordings"
REVIEW = ROOT / "runs/golden_review"
ROW = re.compile(r'@\("(win11_[0-9]+_[a-z0-9_]+)", "([^"]+)"\),?')


def read_plan(path: Path) -> list[tuple[str, str]]:
    """Read the task strings as data. Never evaluate the PowerShell file."""
    rows = []
    seen = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line in ("", "$tasks = @(", ")"):
            continue
        match = ROW.fullmatch(line)
        if not match or match[1] in seen:
            raise ValueError(f"Invalid or duplicate task on row {len(rows) + 1}")
        seen.add(match[1])
        goal = re.sub(r"\s*Press Ctrl\+Alt\+X\.?$", "", match[2], flags=re.I)
        rows.append((match[1], goal))
    if not rows:
        raise ValueError("Task list is empty")
    return rows


def group(key: str) -> str:
    return key.split("_")[2]


def inspect_take(folder: Path) -> tuple[bool, str]:
    import pyarrow.parquet as pq

    manifest = json.loads((folder / "meta/recording_manifest.json").read_text(encoding="utf-8"))
    qa = manifest["qa_report"]
    counts = Counter()
    for shard in (folder / "data").rglob("*.parquet"):
        counts.update(pq.read_table(shard, columns=["action_kind"])["action_kind"].to_pylist())
    sync = float(qa["p95_sync_error_ms"])
    active = sum(counts[i] for i in (0, 1, 2, 4, 5, 6, 7))
    summary = (f"{active} interactions   /   {counts[9]} stop   /   {sync:.2f} ms sync P95")
    ok = (active > 0 and manifest["capture_backend"] == "wgc"
          and qa.get("sync_within_5ms") is True and 0 <= sync < 5
          and qa.get("pass_rate") == 1 and sum(counts.values()) == manifest["cleaned_step_count"])
    return ok, summary


def keep_take(folder: Path, dest: Path) -> None:
    """Promote this take only, keeping manifest paths valid after the rename."""
    if dest.exists():
        raise FileExistsError(f"Already exists, kept this take in review: {folder}")
    path = folder / "meta/recording_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for record in [manifest, *manifest.get("episode_records", [])]:
        info = record["shard_info"]
        for field in ("shards", "videos"):
            info[field] = [str(dest / Path(p).relative_to(folder)) for p in info.get(field, [])]
        record["operator_confirmed_human_completion"] = True
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # On Windows rename refuses to replace an existing destination.
    folder.rename(dest)
    (dest / "meta" / tmp.name).replace(dest / "meta" / path.name)


def watch_focused_input(root: tk.Tk, label: ttk.Label) -> None:
    """Count device events only in the test app. No key codes, device IDs or text are saved."""
    import ctypes as c
    from ctypes import wintypes as w

    class Device(c.Structure):
        _fields_ = [("page", w.USHORT), ("usage", w.USHORT), ("flags", w.DWORD), ("hwnd", w.HWND)]

    class Header(c.Structure):
        _fields_ = [("kind", w.DWORD), ("size", w.DWORD), ("device", w.HANDLE), ("param", w.WPARAM)]

    user, controls = c.WinDLL("user32"), c.WinDLL("comctl32")
    callback = c.WINFUNCTYPE(c.c_ssize_t, w.HWND, w.UINT, w.WPARAM, w.LPARAM, c.c_size_t, c.c_size_t)
    controls.SetWindowSubclass.argtypes = [w.HWND, callback, c.c_size_t, c.c_size_t]
    controls.DefSubclassProc.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
    controls.DefSubclassProc.restype = c.c_ssize_t
    user.RegisterRawInputDevices.argtypes = [c.POINTER(Device), w.UINT, w.UINT]
    user.GetRawInputData.argtypes = [w.HANDLE, w.UINT, c.c_void_p, c.POINTER(w.UINT), w.UINT]
    size = c.sizeof(Header)
    counts = [0, 0]
    buffer = c.create_string_buffer(128)

    @callback
    def on_message(hwnd, msg, wp, lp, _id, _data):
        if msg == 0x00FF and wp == 0:  # WM_INPUT, RIM_INPUT (foreground)
            n = w.UINT(len(buffer))
            read = user.GetRawInputData(lp, 0x10000003, buffer, c.byref(n), size)
            if read >= size + 6:
                kind = Header.from_buffer(buffer).kind
                if kind == 0 and c.c_ushort.from_buffer(buffer, size + 4).value & 1:
                    counts[0] += 1  # RAWMOUSE left button down
                elif kind == 1:
                    counts[1] += 1  # RAWKEYBOARD packet, including releases
            c.memset(buffer, 0, len(buffer))
        return controls.DefSubclassProc(hwnd, msg, wp, lp)

    hwnd = root.winfo_id()
    devices = (Device * 2)(Device(1, 2, 0, hwnd), Device(1, 6, 0, hwnd))
    root._input_callback = on_message  # retain for the test window's entire lifetime
    if not controls.SetWindowSubclass(hwnd, on_message, 1, 0) or not user.RegisterRawInputDevices(
        devices, 2, c.sizeof(Device)
    ):
        raise OSError("Raw Input test unavailable")

    def display():
        label.configure(text=f"Raw Input   /   left clicks {counts[0]}     keyboard packets {counts[1]}")
        root.after(150, display)

    display()


def input_test(root: tk.Tk) -> None:
    """Test ordinary application delivery. No camera, recorder, input injection or global hooks."""
    root.title("AVCS  /  Input test")
    panel = ttk.Frame(root, padding=24)
    panel.pack(fill="both", expand=True)
    ttk.Label(panel, text="Can the app receive input?", font=("Segoe UI", 17, "bold")).pack(anchor="w")
    ttk.Label(panel, text="Click the blue box, then type SKY42 in the field below.").pack(anchor="w", pady=10)
    box = tk.Label(panel, text="Click here", bg="#1558ad", fg="white",
                   font=("Segoe UI", 15, "bold"), pady=20)
    box.pack(fill="x")
    code = tk.StringVar()
    entry = ttk.Entry(panel, textvariable=code, font=("Segoe UI", 17))
    entry.pack(fill="x", pady=12)
    status = ttk.Label(panel, text="Waiting for a click and SKY42")
    status.pack(anchor="w")
    clicked = False

    def update(*_):
        correct = code.get().strip().upper() == "SKY42"
        status.configure(text=f"Click  {'OK' if clicked else 'waiting'}     Text  {'OK' if correct else 'waiting'}")

    def click(_):
        nonlocal clicked
        clicked = True
        box.configure(text="Click received", bg="#176645")
        entry.focus_set()
        update()

    box.bind("<Button-1>", click)
    code.trace_add("write", update)
    raw = ttk.Label(panel, text="Raw Input test unavailable")
    raw.pack(anchor="w", pady=8)
    if sys.platform == "win32":
        try:
            watch_focused_input(root, raw)
        except (OSError, AttributeError):
            pass
    ttk.Label(panel, text="Only this window is tested. Nothing is saved.\n"
              "Keep hands off the mouse and keyboard during the agent test.").pack(anchor="w", pady=8)


def queue_window(root: tk.Tk, plan: Path = PLAN) -> None:
    rows = read_plan(plan)
    pending = [(k, text) for k, text in rows if not (RECORDINGS / k).exists()]
    root.title("AVCS  /  Human Golden recordings")
    panel = ttk.Frame(root, padding=24)
    panel.pack(fill="both", expand=True)
    header = ttk.Label(panel, font=("Segoe UI", 15, "bold"))
    header.pack(anchor="w")
    selection = ttk.Combobox(panel, state="readonly", width=28,
                             values=["All apps"] + sorted({group(k) for k, _ in pending}))
    selection.current(0)
    selection.pack(anchor="w", pady=10)
    goal = ttk.Label(panel, wraplength=540, font=("Segoe UI", 13), justify="left")
    goal.pack(anchor="w", pady=8)
    ttk.Label(panel, text="Human demonstrations only. Prepare the app using disposable content.\n"
              "Record hides this panel and captures the desktop and input for up to 22 s.\n"
              "Start at the ready sound. Finish early with Ctrl+Alt+X.\n"
              "Unused takes stay in runs/golden_review for local review.").pack(anchor="w", pady=8)
    status = ttk.Label(panel, wraplength=540, foreground="#18528a")
    status.pack(anchor="w", pady=8)
    controls = ttk.Frame(panel)
    controls.pack(fill="x")
    current = None
    candidate = None
    busy = False

    def show(*_):
        nonlocal current
        current = next((item for item in pending
                        if selection.current() == 0 or group(item[0]) == selection.get()), None)
        header.configure(text=f"{len(pending)} remaining    /    {current[0] if current else 'Group finished'}")
        goal.configure(text=current[1] if current else "Select another group or close the window.")
        record.configure(state="normal" if current else "disabled", text="Record")
        skip.configure(state="normal" if current else "disabled")
        keep.configure(state="disabled")
        status.configure(text="Ready" if current else "")

    def later():
        if current and not busy and candidate is None:
            pending.remove(current)
            show()

    def commit():
        nonlocal candidate
        if not current or not candidate or busy:
            return
        dest = RECORDINGS / current[0]
        try:
            RECORDINGS.mkdir(exist_ok=True, parents=True)
            keep_take(candidate, dest)
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("Could not keep take", str(exc))
            return
        candidate = None
        pending.remove(current)
        selection.configure(state="readonly")
        show()

    def start():
        nonlocal candidate, busy
        if busy or not current:
            return
        key, text = current
        folder = REVIEW / f"{key}_{uuid.uuid4().hex[:8]}"
        folder.mkdir(parents=True)
        busy = True
        candidate = None
        selection.configure(state="disabled")
        root.withdraw()

        def finish(ok, message):
            nonlocal busy, candidate
            busy = False
            candidate = folder if ok else None
            record.configure(text="Retry")
            keep.configure(state="normal" if ok else "disabled")
            skip.configure(state="normal")
            selection.configure(state="disabled" if ok else "readonly")
            status.configure(text=message + ("\nKeep only if you completed the task yourself."
                                            if ok else f"\nReview only. See {folder.name} in runs/golden_review."))
            root.deiconify()
            root.lift()

        def poll(child):
            if child.poll() is None:
                root.after(120, poll, child)
                return
            try:
                ok, summary = inspect_take(folder)
                finish(ok and child.returncode == 0, summary)
            except Exception as exc:
                finish(False, f"Capture unavailable. See recorder.log. {exc}")

        def launch():
            try:
                with (folder / "recorder.log").open("w", encoding="utf-8") as log:
                    child = subprocess.Popen([
                        str(ROOT / ".venv/Scripts/python.exe"), "-m", "avcs.data.native_recorder",
                        "--record", "--backend", "wgc", "--fps", "240", "--duration", "22",
                        "--ready-beep", "--output", str(folder), "--task", text,
                    ], cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW,
                        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            except OSError as exc:
                finish(False, str(exc))
                return
            poll(child)

        root.after(350, launch)

    def skip_take():
        nonlocal candidate
        candidate = None
        selection.configure(state="readonly")
        later()

    record = ttk.Button(controls, text="Record", command=start)
    keep = ttk.Button(controls, text="Keep & next", command=commit)
    skip = ttk.Button(controls, text="Skip for now", command=skip_take)
    for button in (record, keep, skip):
        button.pack(side="left", padx=4)
    selection.bind("<<ComboboxSelected>>", show)
    show()


if __name__ == "__main__":
    window = tk.Tk()
    try:
        if sys.argv[1:] == ["--human"]:
            queue_window(window)
        else:
            input_test(window)
        window.mainloop()
    except Exception as error:
        messagebox.showerror("AVCS", str(error))
        raise
