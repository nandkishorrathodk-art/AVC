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

# Win32 OEM virtual keys (0xBA..0xC0, 0xDB..0xDE) exceed the 128-code checkpoint
# embedding table (`num_hid_codes=128`). Map them losslessly into unused/reserved
# Win32 VK slots strictly in [0, 127] with zero collisions against standard keys
# (0x08..0x09, 0x0C..0x0D, 0x10..0x14, 0x1B, 0x20..0x28, 0x2D..0x2E, 0x30..0x39,
# 0x41..0x5C, 0x70..0x7B).
OEM_VK_TO_MODEL_HID = {
    0xBA: 0x3A,  # ;:
    0xBB: 0x3B,  # =+
    0xBC: 0x3C,  # ,<
    0xBD: 0x3D,  # -_
    0xBE: 0x3E,  # .>
    0xBF: 0x3F,  # /?
    0xC0: 0x40,  # `~
    0xDB: 0x0E,  # [{
    0xDC: 0x0F,  # \|
    0xDD: 0x07,  # ]}
    0xDE: 0x5E,  # '"
}
MODEL_HID_TO_OEM_VK = {hid: vk for vk, hid in OEM_VK_TO_MODEL_HID.items()}


def vk_to_model_hid(vk: int) -> int:
    """Map a Win32 virtual-key code into the compact [0, 127] model HID table."""
    if isinstance(vk, bool) or not isinstance(vk, int) or vk < 0:
        return -1
    if vk in OEM_VK_TO_MODEL_HID:
        return OEM_VK_TO_MODEL_HID[vk]
    if 0 <= vk < 128 and vk not in MODEL_HID_TO_OEM_VK:
        return vk
    return -1


def model_hid_to_vk(hid: int) -> int:
    """Invert ``vk_to_model_hid`` back to a Win32 virtual-key code."""
    if isinstance(hid, bool) or not isinstance(hid, int) or not (0 <= hid < 128):
        return -1
    if hid in MODEL_HID_TO_OEM_VK:
        return MODEL_HID_TO_OEM_VK[hid]
    return hid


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
