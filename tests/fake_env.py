"""FakeEnv：按帧脚本驱动的 nes-py 替身，供 probe / solver 单测使用（不碰 ROM）。

规格：``script[i] = dict(x=..., y=..., scroll=..., lives=...)``，越界时复用最后一帧。
下标口径：script 下标 = 帧下标（0-based）。第 n 次 ``step`` 之后读到 ``script[n-1]``；
游标为 0（快照点）时读 ``script[0]``。因此「第 j 帧死亡」↔ ``dead_frame == j``。

所有返回值都 & 0xFF 掩码：np.uint8 赋值不做掩码会抛 OverflowError（y=258 实测踩到）。
"""
from __future__ import annotations

import numpy as np

# 与 configs/games.toml 的 supermario 一致
X_ADDR = 0x03AD
Y_ADDR = 0x03B8
SCROLL_X_ADDR = 0x071C
SCROLL_PAGE_ADDR = 0x071A
LIVES_ADDR = 0x075A
LEVEL0_ADDR = 0x075F         # SMB 关卡号高字节（世界/关卡）
LEVEL1_ADDR = 0x0760         # SMB 关卡号低字节（关内序号）


class FakeEnv:
    """按帧脚本驱动：script[i] 是第 i 帧的 (x, y, scroll, lives)。"""

    def __init__(self, script: list[dict], *, screen_shape=(240, 256, 3)) -> None:
        if not script:
            raise ValueError("script 不能为空")
        self.script = [dict(f) for f in script]
        self._screen_shape = tuple(screen_shape)
        self.cursor = 0
        self.lives_state = int(self.script[0].get("lives", 3)) & 0xFF
        self.steps = 0          # step 调用总次数（跨候选累计，用于断言“提前终止”）

    # ---------- 帧数据 ----------
    def _frame(self) -> dict:
        idx = self.cursor - 1 if self.cursor >= 1 else 0
        idx = max(0, min(idx, len(self.script) - 1))
        return self.script[idx]

    def _value(self, addr: int, f: dict) -> int:
        scroll = int(f.get("scroll", 0))
        if addr == X_ADDR:
            return int(f.get("x", 0))
        if addr == Y_ADDR:
            return int(f.get("y", 0))
        if addr == SCROLL_X_ADDR:
            return scroll & 0xFF
        if addr == SCROLL_PAGE_ADDR:
            return (scroll >> 8) & 0xFF
        if addr == LIVES_ADDR:
            return int(f.get("lives", self.lives_state))
        if addr == LEVEL0_ADDR:
            return int(f.get("level0", 0))
        if addr == LEVEL1_ADDR:
            return int(f.get("level1", 0))
        return 0

    # ---------- nes-py 接口子集 ----------
    def step(self, bits):
        self.cursor += 1
        self.steps += 1
        obs = np.zeros(self._screen_shape, dtype=np.uint8)
        return obs, 0.0, False, False, {}

    def load_state(self, s):
        cursor, lives = s
        self.cursor = int(cursor)
        self.lives_state = int(lives)

    def dump_state(self):
        return (self.cursor, self.lives_state)

    def ram_values(self, addrs):
        f = self._frame()
        return [int(self._value(int(a), f)) & 0xFF for a in addrs]
