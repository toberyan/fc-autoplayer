"""NES 手柄位表与打包函数。

nes-py 9.x 的动作空间是 Discrete(256)，一个整数就是一个 8 bit 位图。位序来自
nes-py 的 `get_keys_to_action()`：

    right=7, left=6, down=5, up=4, start=3, select=2, B=1, A=0

注意 A 是跳跃，B 是跑/射击（马里奥）；不同游戏用 action_overrides 覆盖。
"""
from __future__ import annotations

from enum import IntEnum


class Button(IntEnum):
    A = 0
    B = 1
    SELECT = 2
    START = 3
    UP = 4
    DOWN = 5
    LEFT = 6
    RIGHT = 7


BUTTON_NAMES: dict[str, Button] = {b.name.lower(): b for b in Button}
BUTTON_NAMES.update({
    "jump": Button.A,
    "run": Button.B,
    "fire": Button.B,
    "shoot": Button.B,
    "pause": Button.START,
})


def bit(button: str | Button | int) -> int:
    """返回一个按键对应的位值。"""
    if isinstance(button, Button):
        return 1 << int(button)
    if isinstance(button, int):
        if not 0 <= button <= 7:
            raise ValueError(f"按键位必须在 0..7，得到 {button!r}")
        return 1 << button
    key = str(button).strip().lower()
    if key not in BUTTON_NAMES:
        raise KeyError(f"未知按键 {button!r}，可用：{sorted(BUTTON_NAMES)}")
    return 1 << int(BUTTON_NAMES[key])


def pack(*buttons: str | Button | int) -> int:
    """把多个按键打包成一个 0..255 的位图。"""
    bits = 0
    for b in buttons:
        if isinstance(b, str) and ("," in b or "+" in b or "|" in b):
            for part in b.replace("|", ",").replace("+", ",").split(","):
                if part.strip():
                    bits |= bit(part.strip())
        else:
            bits |= bit(b)
    return bits


def unpack(bits: int) -> tuple[str, ...]:
    """把位图拆成按键名，按 A..RIGHT 顺序。"""
    value = int(bits)
    if not 0 <= value <= 255:
        raise ValueError(f"bits 必须在 0..255，得到 {bits!r}")
    return tuple(b.name.lower() for b in Button if value & (1 << int(b)))


def describe(bits: int) -> str:
    names = unpack(bits)
    return "+".join(names) if names else "none"


def any_of(bits: int, *names: str | Button | int) -> bool:
    mask = 0
    for n in names:
        mask |= bit(n)
    return bool(int(bits) & mask)
