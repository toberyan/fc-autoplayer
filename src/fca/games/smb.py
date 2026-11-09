"""SMB 关卡表：把 8×4 的规范关卡映射到 RAM marker。

实测（目标 ROM）：1-1 起点 marker=0、清关后 1；1-2 起点 2、清关后 3；
1-2 清关画面已显示 HUD 1-3，1-3 起点 marker=3（castle 在左侧，与 1-3 地图
一致）。这说明简单的 ``(world<<4)|(level*2)`` 不是全局规律，表里保留逐关
覆盖；未覆盖的 30 关只是暂定值，必须由实际起点/清关事件逐关复核，不能
仅凭本表宣称完成。
"""
from __future__ import annotations

from dataclasses import dataclass

WORLDS = 8
LEVELS_PER_WORLD = 4

# 已由真实轨迹/画面校准的起点覆盖。其余关卡沿用暂定公式，不能当已验证。
_START_OVERRIDES: dict[tuple[int, int], int] = {
    (1, 3): 3,
}


@dataclass(frozen=True)
class SmbLevel:
    world: int          # 1..8（对外）
    level: int          # 1..4（对外）
    id: str
    start_marker: int
    target_marker: int

    @property
    def verified(self) -> bool:
        """已经用真实 ROM 轨迹验证过起止 marker 的关卡。"""
        return self.id in {"1-1", "1-2"}


def start_marker(world: int, level: int) -> int:
    """world/level 都是 1-based；返回 ``($075F<<4)|$0760`` 的期望起点。"""
    w, l = int(world), int(level)
    if not 1 <= w <= WORLDS or not 1 <= l <= LEVELS_PER_WORLD:
        raise ValueError(f"关卡越界：{world}-{level}")
    if (w, l) in _START_OVERRIDES:
        return _START_OVERRIDES[(w, l)]
    return ((w - 1) << 4) | ((l - 1) * 2)


def smb_levels() -> tuple[SmbLevel, ...]:
    out = []
    for w in range(1, WORLDS + 1):
        for l in range(1, LEVELS_PER_WORLD + 1):
            s = start_marker(w, l)
            out.append(SmbLevel(w, l, f"{w}-{l}", s, s + 1))
    return tuple(out)


def smb_level(world: int, level: int) -> SmbLevel:
    for item in smb_levels():
        if item.world == int(world) and item.level == int(level):
            return item
    raise KeyError(f"没有关卡 {world}-{level}")
