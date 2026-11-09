"""平台/精灵相位指纹：从 OAM（$0200-$02FF）提取，而不是只玩家位移。

SMB 的移动平台、敌人、火棒都是 OAM sprite。同一玩家位置下，平台相位不同
意味着未来可达性不同；现有 ``search._fp_front_dynamic`` 只编码玩家状态，
会把这类状态合并。本模块给离线教师/档案提供显式相位键。
"""
from __future__ import annotations

import numpy as np


def oam_sprites(ram) -> tuple[tuple[int, int, int, int], ...]:
    """返回可见 OAM sprite 的 (y, x, tile, attr)，已按位置排序。

    NES OAM 四字节布局是 ``(y, tile, attr, x)``；不能把第二字节当 x。
    """
    page = np.asarray(ram, dtype=np.uint8)[0x200:0x300].reshape(64, 4)
    out = []
    for y, tile, attr, x in page:
        if int(y) >= 240:       # 屏幕外/隐藏 sprite 不参与相位
            continue
        if y == 0 and x == 0 and tile == 0:
            continue            # 未使用 slot
        out.append((int(y), int(x), int(tile), int(attr)))
    return tuple(sorted(out))


def oam_phase(ram, quant: int = 4) -> tuple[tuple[int, int, int], ...]:
    """量化后的平台/精灵相位；同一玩家状态、不同平台位置会得到不同键。"""
    q = max(1, int(quant))
    return tuple((y // q, x // q, tile) for y, x, tile, _attr in oam_sprites(ram))


def platform_phase(ram, quant: int = 4) -> tuple[tuple[int, int, int], ...]:
    """别名：任务书里的“平台状态”即 OAM 相位。"""
    return oam_phase(ram, quant)


def screen_phase(frame, top: int = 32, grid=(16, 15), levels: int = 4) -> tuple:
    """屏幕块哈希：移动平台是背景 tile 时，OAM 看不到它，用画面低频相位补充。

    ``grid=(cols, rows)`` 把 playfield 块均值量化到 ``levels`` 档；同一平台
    位置/运动相位得到同一键，平台移动后键改变。这是教师侧观察，不进入动作。
    """
    arr = np.asarray(frame, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    arr = arr[int(top):, :]
    rows, cols = int(grid[1]), int(grid[0])
    h, w = arr.shape
    ys = np.linspace(0, h, rows + 1).astype(int)
    xs = np.linspace(0, w, cols + 1).astype(int)
    q = max(2, int(levels))
    out = []
    for r in range(rows):
        for c in range(cols):
            block = arr[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
            if block.size == 0:
                out.append(0)
                continue
            v = float(block.mean())
            out.append(min(q - 1, int(v / (255.0 / q))))
    return tuple(out)


def foot_support(frame, x: int, y: int, *, width: int = 16,
                 height: int = 32, tol: int = 2) -> bool:
    """脚底是否踩在绿色平台顶面（像素级，不是 y 不变）。

    SMB 玩家 RAM 的 y 是碰撞盒顶部，脚底 = y + height；平台顶是画面中的
    绿色横条。只检查脚底行 ±tol 内、玩家横向范围内的绿色像素。
    """
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return False
    h, w = arr.shape[:2]
    x0 = max(0, int(x))
    x1 = min(w, int(x) + int(width))
    foot = int(y) + int(height)
    for row in range(max(0, foot - int(tol)), min(h, foot + int(tol) + 1)):
        band = arr[row, x0:x1].astype(np.int16)
        r, g, b = band[:, 0], band[:, 1], band[:, 2]
        green = (g > 100) & (g > r + 30) & (g > b + 30)
        # SMB 的移动平台/砖平台常为橙色；只认绿色会漏掉 1-3 的升降平台。
        orange = (r > 150) & (r > g + 40) & (b < 110) & (g < 190)
        if np.any(green | orange):
            return True
    return False


def support_id(frame, x: int, y: int, wx: int, *, width: int = 16,
               height: int = 32, tol: int = 2) -> tuple:
    """接触平台的身份：颜色 + 平台顶行 + world x 桶（移动平台用相位补充）。"""
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return ("none", -1, -1)
    h, w = arr.shape[:2]
    x0 = max(0, int(x))
    x1 = min(w, int(x) + int(width))
    foot = int(y) + int(height)
    for row in range(max(0, foot - int(tol)), min(h, foot + int(tol) + 1)):
        band = arr[row, x0:x1].astype(np.int16)
        r, g, b = band[:, 0], band[:, 1], band[:, 2]
        green = (g > 100) & (g > r + 30) & (g > b + 30)
        orange = (r > 150) & (r > g + 40) & (b < 110) & (g < 190)
        if np.any(green):
            return ("green", row // 4, int(wx) // 32)
        if np.any(orange):
            return ("orange", row // 4, int(wx) // 32)
    return ("none", -1, -1)
