"""动作宏：把“意图”展开成帧精确的按键序列。

两条规则：
  - 方向/跑是电平信号，快环应该持续重发，不要用固定帧数切成脉冲；
  - 跳/开始是边沿信号，必须脉冲后松开，否则游戏会当成一直按住。

MacroPlayer 只负责脉冲序列；持续按键由调用方用 ActionCommand(ttl=...) 维持。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .buttons import Button, pack


@dataclass(frozen=True)
class Pulse:
    bits: int
    frames: int

    def __post_init__(self) -> None:
        if self.frames < 1:
            raise ValueError(f"Pulse.frames 必须 >=1，得到 {self.frames}")


# 注意：A=跳，B=跑/射击。方向键用枚举，避免魔法数字。
RIGHT = pack(Button.RIGHT)
LEFT = pack(Button.LEFT)
JUMP = pack(Button.A)
RUN = pack(Button.B)
START = pack(Button.START)


MACROS: dict[str, tuple[Pulse, ...]] = {
    # 持续类：调用方用 ttl 保持；这里的帧数只作为最小脉冲
    "run_right": (Pulse(RIGHT, 6),),
    "run_left": (Pulse(LEFT, 6),),
    "run_right_fire": (Pulse(RIGHT | RUN, 4), Pulse(RIGHT, 2)),
    # 边沿类
    "jump_hold": (Pulse(JUMP, 4),),
    "jump_right": (Pulse(JUMP | RIGHT, 4), Pulse(RIGHT, 8)),
    "jump_over": (Pulse(JUMP | RIGHT, 3), Pulse(RIGHT, 6)),
    "move_away": (Pulse(LEFT, 8),),
    "pause": (Pulse(START, 2),),
    "boot_start": (Pulse(START, 3),),
    "wait": (Pulse(0, 6),),
}


class MacroPlayer:
    """按帧消费脉冲序列，返回当前帧应输出的位图。"""

    def __init__(self) -> None:
        self._queue: deque[Pulse] = deque()
        self._remaining = 0
        self._current = 0
        self.name = ""

    @property
    def busy(self) -> bool:
        return self._remaining > 0 or bool(self._queue)

    @property
    def remaining(self) -> int:
        return self._remaining + sum(p.frames for p in self._queue)

    def play(self, macro: str | Pulse | tuple[Pulse, ...], preempt: bool = False) -> None:
        if preempt:
            self._queue.clear()
            self._remaining = 0
            self._current = 0
        pulses = MACROS[macro] if isinstance(macro, str) else macro
        if isinstance(pulses, Pulse):
            pulses = (pulses,)
        self._queue.extend(pulses)
        self.name = macro if isinstance(macro, str) else "custom"
        if self._remaining == 0:
            self._advance()

    def _advance(self) -> None:
        while self._remaining == 0 and self._queue:
            p = self._queue.popleft()
            self._current = p.bits
            self._remaining = p.frames

    def tick(self) -> int:
        """推进一帧并返回本帧位图。队列空时返回 0。"""
        if self._remaining == 0:
            self._advance()
        if self._remaining == 0:
            return 0
        bits = self._current
        self._remaining -= 1
        if self._remaining == 0:
            self._advance()
            if self._remaining == 0:
                self.name = ""
        return bits

    def clear(self) -> None:
        self._queue.clear()
        self._remaining = 0
        self._current = 0
        self.name = ""
