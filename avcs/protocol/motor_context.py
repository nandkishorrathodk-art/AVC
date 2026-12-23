"""Previous local motor command supplied with a streamed RGB observation."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple


# Checkpoint embedding order. The extra embedding at len(ACTION_VOCAB_10)
# represents unavailable action history.
ACTION_VOCAB_10 = (
    "left_click", "right_click", "double_click", "mouse_move", "drag_start",
    "scroll", "hotkey", "type_text", "wait", "stop",
)


def next_motor_prior(previous: int, observed: int) -> int:
    """Replay one recorded step. An idle frame issues no new motor command."""
    if observed == ACTION_VOCAB_10.index("wait"):
        return previous
    if 0 <= observed < ACTION_VOCAB_10.index("wait"):
        return observed
    # End of episode or unrecognized action.
    return len(ACTION_VOCAB_10)


@dataclass(frozen=True)
class MotorContext:
    seq: int = 0
    action: Optional[str] = None
    cursor_xy: Tuple[float, float] = (0.5, 0.5)
    # A disposition also covers skipped/expired proposals. Only seq marks a
    # completed injection. None preserves the original streaming protocol.
    resolved_seq: Optional[int] = None

    def __post_init__(self) -> None:
        if type(self.seq) is not int or self.seq < 0:
            raise ValueError("motor context requires a non-negative source sequence")
        if self.resolved_seq is not None and (
            type(self.resolved_seq) is not int or self.resolved_seq < self.seq
        ):
            raise ValueError("resolved_seq must include the last completed motor action")
        if self.action is not None and self.action not in ACTION_VOCAB_10[:8]:
            raise ValueError("unknown motor action")
        if not isinstance(self.cursor_xy, (tuple, list)) or len(self.cursor_xy) != 2 or not all(
            type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in self.cursor_xy
        ):
            raise ValueError("motor cursor must contain two finite normalized coordinates")
        object.__setattr__(self, "cursor_xy", tuple(self.cursor_xy))
        if self.seq == 0 and (self.action is not None or self.cursor_xy != (0.5, 0.5)):
            raise ValueError("initial motor context requires unknown action and default cursor")

    @property
    def action_index(self) -> int:
        return ACTION_VOCAB_10.index(self.action) if self.action is not None else len(ACTION_VOCAB_10)

    @classmethod
    def from_frame(cls, header: dict) -> Optional[MotorContext]:
        if "motor_context" not in header:
            return None
        data = header["motor_context"]
        if not isinstance(data, dict):
            raise ValueError("motor_context must be an object")
        context = cls(seq=data["seq"], action=data["action"], cursor_xy=data["cursor_xy"],
                      resolved_seq=data.get("resolved_seq"))
        if type(header.get("seq")) is not int or (context.resolved_seq or context.seq) >= header["seq"]:
            raise ValueError("motor context must precede the source frame")
        return context
