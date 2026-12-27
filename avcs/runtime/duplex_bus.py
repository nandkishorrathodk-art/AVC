"""Thread-safe full-duplex control bus for Thinker -> Actor/Talker coordination.

Provides instant user barge-in cancellation, monotonic ``goal_epoch`` fencing so
stale actions proposed before an interruption can never reach ``CapabilityKernel``
or ``HandMotor``, and a bounded queue for streaming Talker audio/text chunks.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Callable, Deque, Dict, List, Optional


@dataclass(frozen=True)
class GoalUpdate:
    epoch: int
    goal: str
    source: str
    timestamp_s: float


class FullDuplexControlBus:
    """Coordinated goal, interrupt (barge-in), and Talker queue across async streams."""

    def __init__(
        self,
        *,
        initial_goal: str = "",
        max_talker_chunks: int = 16,
        on_cancel: Optional[Callable[[str, int], None]] = None,
    ) -> None:
        if max_talker_chunks < 1:
            raise ValueError("max_talker_chunks must be >= 1")
        self._lock = threading.Lock()
        self._epoch = 1 if initial_goal else 0
        self._goal = str(initial_goal)
        self._goal_source = "user" if initial_goal else "none"
        self._last_update_s = time.monotonic()
        self._last_interrupt_reason: Optional[str] = None
        self._interrupt_count = 0
        self._stale_rejected = 0
        self._talker_queue: Deque[str] = deque(maxlen=int(max_talker_chunks))
        self._on_cancel = on_cancel

    def publish_goal(self, goal: str, *, source: str = "user") -> GoalUpdate:
        """Advance ``goal_epoch`` and publish a fresh goal (invalidating older actions)."""
        clean = str(goal or "").strip()
        if not clean:
            raise ValueError("goal must be non-empty")
        now = time.monotonic()
        with self._lock:
            self._epoch += 1
            self._goal = clean
            self._goal_source = str(source)
            self._last_update_s = now
            self._last_interrupt_reason = None
            return GoalUpdate(self._epoch, self._goal, self._goal_source, now)

    def current(self) -> GoalUpdate:
        with self._lock:
            return GoalUpdate(self._epoch, self._goal, self._goal_source, self._last_update_s)

    def is_current(self, epoch: int) -> bool:
        """Return True iff ``epoch`` matches the latest active goal epoch."""
        if isinstance(epoch, bool) or not isinstance(epoch, int):
            return False
        with self._lock:
            ok = epoch == self._epoch and bool(self._goal)
            if not ok:
                self._stale_rejected += 1
            return ok

    def interrupt(self, reason: str = "user_barge_in") -> int:
        """Barge-in interrupt: clear queued speech, advance epoch, and fire cancel hook."""
        clean_reason = str(reason or "user_barge_in").strip()
        with self._lock:
            self._epoch += 1
            self._goal = ""
            self._goal_source = "interrupted"
            self._last_update_s = time.monotonic()
            self._last_interrupt_reason = clean_reason
            self._interrupt_count += 1
            self._talker_queue.clear()
            new_epoch = self._epoch
            hook = self._on_cancel
        if hook is not None:
            hook(clean_reason, new_epoch)
        return new_epoch

    def push_talker_chunk(self, text: str, *, epoch: int) -> bool:
        """Enqueue a Talker chunk only if it belongs to the active ``goal_epoch``."""
        if not text:
            return False
        with self._lock:
            if epoch != self._epoch:
                self._stale_rejected += 1
                return False
            self._talker_queue.append(str(text))
            return True

    def drain_talker_chunks(self) -> List[str]:
        with self._lock:
            out = list(self._talker_queue)
            self._talker_queue.clear()
            return out

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            return {
                "epoch": self._epoch,
                "active": bool(self._goal),
                "goal_source": self._goal_source,
                "interrupt_count": self._interrupt_count,
                "last_interrupt_reason": self._last_interrupt_reason,
                "stale_rejected": self._stale_rejected,
                "queued_talker_chunks": len(self._talker_queue),
            }


__all__ = ["FullDuplexControlBus", "GoalUpdate"]
