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


# SMB 玩家状态（$001D）：0=站在平台/地面上，1/2/3=跳跃/下落等非接地状态。
# 旧检测只看脚底附近颜色，马里奥自己的橙色像素会在空中命中；把模拟器自己的
# 接地状态作为主判据，像素只用于识别“踩在什么颜色/位置的平台”。
PLAYER_STATE_ADDR = 0x001D

# 像素分类编号；只用于脚底支撑判定，不是完整 NES 调色板。
_CLS_OTHER, _CLS_SKY, _CLS_GREEN, _CLS_ORANGE, _CLS_TAN = 0, 1, 2, 3, 4
_PLATFORM_CLASSES = (_CLS_GREEN, _CLS_ORANGE, _CLS_TAN)
_CLASS_NAMES = {
    _CLS_GREEN: "green",
    _CLS_ORANGE: "orange",
    _CLS_TAN: "tan",
}


def _classify_rows(band: np.ndarray) -> np.ndarray:
    """把 RGB 像素分成天空/绿/橙/土黄；返回 (rows, cols) 的类别矩阵。"""
    band = band.astype(np.int16)
    r, g, b = band[:, :, 0], band[:, :, 1], band[:, :, 2]
    out = np.zeros(band.shape[:2], dtype=np.uint8)
    out[(g > 100) & (g > r + 30) & (g > b + 30)] = _CLS_GREEN
    out[(r > 150) & (r > g + 30) & (b < 120) & (g < 200)] = _CLS_ORANGE
    # 地面/砖块顶面：浅土黄（如 240,208,176），与橙色块体和马里奥皮肤区分。
    out[(r > 200) & (g > 170) & (b > 130) & (r > b + 20) & (g > b + 10)] = _CLS_TAN
    out[(b > 150) & (b > r + 40) & (b > g + 40)] = _CLS_SKY
    return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """返回连续 True 的 [start, end) 区间。"""
    out: list[tuple[int, int]] = []
    start = None
    for i, v in enumerate(mask.tolist()):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def _platform_contact(frame, x: int, y: int, *, width: int, height: int,
                      tol: int, min_run: int) -> tuple[int, int] | None:
    """在脚底**下方**找一块有顶面、有实体、横向连续的平台。

    返回 ``(类别, 平台顶行)``，找不到返回 None。

    关键约束：
    * 只看 ``foot = y + height`` 及其下方 ``tol`` 行，绝不看脚上方；马里奥
      自己的像素在 ``y..foot-1``，因此不会被当成平台。
    * 平台必须横向连续至少 ``min_run`` 像素，且下一行仍是实体（排除单像素
      噪点/背景细线）。
    * 顶面之上必须是天空/空白，或者“土黄顶面 + 绿色背景”的经典地面组合；
      纯绿色山丘不会因为没有顶面边界而被当作可站立平台。
    """
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return None
    h, w = arr.shape[:2]
    x0 = max(0, int(x) - 2)
    x1 = min(w, int(x) + int(width) + 2)
    foot = int(y) + int(height)
    if x1 - x0 < int(min_run) or foot < 1:
        return None
    for row in range(max(1, foot), min(h, foot + int(tol) + 1)):
        cls = _classify_rows(arr[row:row + 1, x0:x1])[0]
        for start, end in _runs(np.isin(cls, _PLATFORM_CLASSES)):
            if end - start < int(min_run):
                continue
            run_cls = cls[start:end]
            values, counts = np.unique(run_cls, return_counts=True)
            dominant = int(values[int(np.argmax(counts))])
            # 平台体：下一行在同一横向区间内至少一半是实体。
            if row + 1 >= h:
                continue
            below = _classify_rows(arr[row + 1:row + 2, x0 + start:x0 + end])[0]
            if float(np.mean(np.isin(below, _PLATFORM_CLASSES))) < 0.5:
                continue
            # 顶面：上方不是同一类实体；地面允许“土黄顶 + 绿色背景山丘”。
            above = _classify_rows(arr[row - 1:row, x0 + start:x0 + end])[0]
            top = (above == _CLS_SKY) | (above == _CLS_OTHER)
            if dominant == _CLS_TAN:
                top |= (above == _CLS_GREEN)
            if int(np.count_nonzero(top)) < max(2, (end - start) // 4):
                continue
            return dominant, row
    return None


def foot_support(frame, x: int, y: int, *, width: int = 16,
                 height: int = 32, tol: int = 2, grounded: bool | None = None,
                 min_run: int = 8) -> bool:
    """脚底是否有平台支撑。

    ``grounded`` 来自模拟器 ``$001D == 0``（SMB 玩家接地状态）时优先使用：
    接地状态是碰撞引擎的真实结论，不会再被马里奥自身像素或背景山丘欺骗。
    未提供 ``grounded`` 时退回像素检测：只检查脚底及其下方，要求平台顶面 +
    实体下一行 + 横向连续，不再只看“附近有绿色/橙色”。
    """
    if grounded is not None:
        return bool(grounded)
    return _platform_contact(frame, x, y, width=width, height=height,
                             tol=tol, min_run=min_run) is not None


def support_id(frame, x: int, y: int, wx: int, *, width: int = 16,
               height: int = 32, tol: int = 2, grounded: bool | None = None,
               min_run: int = 8) -> tuple[str, int, int]:
    """接触平台的身份：``(颜色, world x 桶, 顶行)``。

    空中（``grounded is False``）一律返回 ``("none", -1, -1)``；接地但像素
    被角色/特效遮挡时返回 ``("grounded", ...)``，让调用方仍能检测“同一平台
    的连续接触”，而不是把遮挡误判成离开平台。
    """
    if grounded is False:
        return ("none", -1, -1)
    contact = _platform_contact(frame, x, y, width=width, height=height,
                                tol=tol, min_run=min_run)
    if contact is None:
        if grounded:
            return ("grounded", int(wx) // 32, int(y) + int(height))
        return ("none", -1, -1)
    cls, row = contact
    return (_CLASS_NAMES.get(cls, "other"), int(wx) // 32, row)
