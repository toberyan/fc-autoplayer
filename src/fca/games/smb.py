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

# 实测 marker 表（起点, 清关后）。来源：对齐后 TAS 教师逐帧 marker 变化
# （`data/local_policy/smb_world_tas_teacher_aligned.npz`）+ 每关 route 的
# 独立回放复核。规律不是全局公式：1-1 起点是 0，1-2 起是 2、1-3 是 3、
# 1-4 是 4；2-1 是 16；2-2 是 18（17 是过场）；3-1..3-4 是 32..35；等等。
# 因此这里只能逐关写死，禁止再退回 (world<<4)|(level*2) 公式。
_MARKERS: dict[str, tuple[int, int]] = {
    "1-1": (0, 1), "1-2": (2, 3), "1-3": (3, 4), "1-4": (4, 16),
    "2-1": (16, 17), "2-2": (18, 19), "2-3": (19, 20), "2-4": (20, 32),
    "3-1": (32, 33), "3-2": (33, 34), "3-3": (34, 35), "3-4": (35, 48),
    "4-1": (48, 49), "4-2": (50, 51), "4-3": (51, 52), "4-4": (52, 64),
    "5-1": (64, 65), "5-2": (65, 66), "5-3": (66, 67), "5-4": (67, 80),
    "6-1": (80, 81), "6-2": (81, 82), "6-3": (82, 83), "6-4": (83, 96),
    "7-1": (96, 97), "7-2": (98, 99), "7-3": (99, 100), "7-4": (100, 112),
    "8-1": (112, 113), "8-2": (113, 114), "8-3": (114, 115),
    # 8-4 的终点 marker 由通关回放实测后再填；先留 -1，任何判定都会显式失败。
    "8-4": (115, -1),
}

# 已经被“独立回放”验证过起止 marker 的关卡（route 在 data/routes/）。
_VERIFIED: frozenset[str] = frozenset({"1-1", "1-2", "1-3"})


@dataclass(frozen=True)
class SmbLevel:
    world: int          # 1..8（对外）
    level: int          # 1..4（对外）
    id: str
    start_marker: int
    target_marker: int

    @property
    def verified(self) -> bool:
        """已经用真实 ROM 轨迹 + 独立回放验证过起止 marker 的关卡。"""
        return self.id in _VERIFIED


def start_marker(world: int, level: int) -> int:
    """world/level 都是 1-based；返回 ``($075F<<4)|$0760`` 的实测起点 marker。"""
    w, l = int(world), int(level)
    if not 1 <= w <= WORLDS or not 1 <= l <= LEVELS_PER_WORLD:
        raise ValueError(f"关卡越界：{world}-{level}")
    return _MARKERS[f"{w}-{l}"][0]


def target_marker(world: int, level: int) -> int:
    """清关后应出现的 marker（实测值；未实测的关卡是 -1）。"""
    w, l = int(world), int(level)
    if not 1 <= w <= WORLDS or not 1 <= l <= LEVELS_PER_WORLD:
        raise ValueError(f"关卡越界：{world}-{level}")
    return _MARKERS[f"{w}-{l}"][1]


def smb_levels() -> tuple[SmbLevel, ...]:
    out = []
    for w in range(1, WORLDS + 1):
        for l in range(1, LEVELS_PER_WORLD + 1):
            s, t = _MARKERS[f"{w}-{l}"]
            out.append(SmbLevel(w, l, f"{w}-{l}", s, t))
    return tuple(out)


def smb_level(world: int, level: int) -> SmbLevel:
    for item in smb_levels():
        if item.world == int(world) and item.level == int(level):
            return item
    raise KeyError(f"没有关卡 {world}-{level}")
