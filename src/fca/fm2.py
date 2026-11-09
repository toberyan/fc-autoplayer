"""FCEUX FM2 输入解析（纯逻辑，不依赖 cv2/nes-py）。

FM2 命令字段顺序：R L D U T S B A（T=Start, S=Select）。枚举值是位序号，
必须用 ``1<<n`` 转成 nes-py 的 8 bit 动作掩码，不能直接 OR 位序号。
"""
from __future__ import annotations

from pathlib import Path

from fca.act.buttons import Button, bit

_FM2_BITS = {
    "R": Button.RIGHT,
    "L": Button.LEFT,
    "D": Button.DOWN,
    "U": Button.UP,
    "T": Button.START,
    "S": Button.SELECT,
    "B": Button.B,
    "A": Button.A,
}


def parse_fm2(path: str | Path) -> list[int]:
    """返回逐帧的 8 bit 动作掩码；非输入行忽略。"""
    out: list[int] = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("|"):
            continue
        parts = line.split("|")
        if len(parts) < 3:
            continue
        buttons = parts[2]
        bits = 0
        for i, ch in enumerate(buttons[:8]):
            if ch != "." and ch in _FM2_BITS:
                bits |= bit(_FM2_BITS[ch])
        out.append(bits)
    return out
