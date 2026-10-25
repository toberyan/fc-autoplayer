"""SMB 多元素伪标注：OAM/RAM + 屏幕颜色/几何。

类别与训练 YAML 保持一致（scripts/collect_smb_dataset.py 的 classes）：
  0 player, 1 enemy_walker, 2 question_block, 3 item,
  4 pipe, 5 pit, 6 ground, 7 goal, 8 coin, 9 enemy_koopa

这些是自动标注，不是人工真值：pipe/ground/pit 依赖颜色与地面行，goal 依赖
关卡 goal_x 与滚动位置。它们足够训练第一版跨元素检测器，也能让 Laya 的
state 出现 pipe/pit/goal/coin；精度仍需人工抽检。

注意：screen 是内核输出的 RGB，不是 BGR。
"""
from __future__ import annotations

import numpy as np

from fca.contracts import Box
from fca.perceive.oam import OamPerception, cluster_sprites, parse_oam

W, H = 256, 240
GROUND_Y = 208

CLASS_NAMES: dict[int, str] = {
    0: "player",
    1: "enemy_walker",
    2: "question_block",
    3: "item",
    4: "pipe",
    5: "pit",
    6: "ground",
    7: "goal",
    8: "coin",
    9: "enemy_koopa",
}


def clip_box(box: Box, w: int = W, h: int = H) -> Box | None:
    x1 = max(0.0, min(float(w), box.x))
    y1 = max(0.0, min(float(h), box.y))
    x2 = max(0.0, min(float(w), box.x2))
    y2 = max(0.0, min(float(h), box.y2))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return Box(x1, y1, x2 - x1, y2 - y1)


def yolo_line(cls: int, box: Box, w: int = W, h: int = H) -> str:
    cx = (box.x + box.w / 2) / w
    cy = (box.y + box.h / 2) / h
    return f"{cls} {cx:.6f} {cy:.6f} {box.w / w:.6f} {box.h / h:.6f}"


def detect_pipes(screen: np.ndarray) -> list[Box]:
    """绿色竖条 = 水管。排除宽绿丘/灌木。"""
    import cv2

    rgb = np.asarray(screen)[:, :, :3].astype(np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask = ((g > 70) & (g > r + 18) & (g > b + 18) & (r < 145)).astype(np.uint8)
    n, _labels, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
    out: list[Box] = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if not (8 <= w <= 40 and 16 <= h <= 120 and area >= 120):
            continue
        if h < w * 0.7 or y + h < 190:
            continue
        box = clip_box(Box(float(x), float(y), float(w), float(h)))
        if box is not None:
            out.append(box)
    return out


def detect_floor(screen: np.ndarray, ground_y: int = GROUND_Y) -> tuple[list[Box], list[Box]]:
    """返回 (ground_segments, pit_segments)。

    看地面行下方 8~24 px 的色带：砖块/管道算实心，天空/坑算空。
    """
    rgb = np.asarray(screen)[:, :, :3].astype(np.int16)
    y0 = max(0, min(H - 1, int(ground_y) + 8))
    y1 = max(y0 + 1, min(H, int(ground_y) + 24))
    band = rgb[y0:y1]
    if band.size == 0:
        return [], []
    r, g, b = band[..., 0], band[..., 1], band[..., 2]
    solid = (((r > 80) & (g > 20) & (b < 140)) |
             ((g > 60) & (g > r + 10) & (g > b + 10)))
    col = solid.any(axis=0)

    def runs(mask: np.ndarray, want: bool) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        start = -1
        for x, v in enumerate(mask):
            if bool(v) == want and start < 0:
                start = x
            elif bool(v) != want and start >= 0:
                spans.append((start, x))
                start = -1
        if start >= 0:
            spans.append((start, len(mask)))
        return spans

    ground = [Box(float(a), float(ground_y), float(b - a), 32.0)
              for a, b in runs(col, True) if b - a >= 8]
    pits = [Box(float(a), float(ground_y), float(b - a), 32.0)
            for a, b in runs(col, False) if b - a >= 8]
    return ground, pits


def detect_goal(screen: np.ndarray, *, goal_x: int, scroll_x: int) -> list[Box]:
    """只在旗杆进入画面时伪标 goal；没到关卡尾就没有标签。"""
    if goal_x <= 0:
        return []
    gx = float(goal_x - scroll_x)
    if not (-12 <= gx <= W + 12):
        return []
    # 旗杆是浅色竖线；用 goal_x 的位置给框，颜色只做弱校验。
    x0 = max(0, int(gx) - 8)
    x1 = min(W, int(gx) + 8)
    if x1 - x0 < 4:
        return []
    patch = np.asarray(screen)[:, x0:x1, :3]
    light = float(((patch[..., 0] > 150) & (patch[..., 1] > 150)
                   & (patch[..., 2] > 120)).mean()) if patch.size else 0.0
    if light < 0.02 and not (0 <= gx <= W):
        return []
    return [Box(float(max(0, x0)), 64.0, float(x1 - x0), 144.0)]


def detect_coins(screen: np.ndarray) -> list[Box]:
    import cv2

    rgb = np.asarray(screen)[:, :, :3].astype(np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask = ((r > 190) & (g > 150) & (b < 90)).astype(np.uint8)
    n, _labels, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
    out: list[Box] = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if not (5 <= w <= 14 and 5 <= h <= 14 and area >= 15):
            continue
        box = clip_box(Box(float(x), float(y), float(w), float(h)))
        if box is not None:
            out.append(box)
    return out


def _koopa_like(cluster, screen: np.ndarray) -> bool:
    b = cluster.box
    x1, y1 = max(0, int(b.x)), max(0, int(b.y))
    x2, y2 = min(W, int(b.x2)), min(H, int(b.y2))
    patch = np.asarray(screen)[y1:y2, x1:x2, :3].astype(np.int16)
    if patch.size == 0:
        return False
    r, g, bch = patch[..., 0], patch[..., 1], patch[..., 2]
    green = float(((g > 70) & (g > r + 20) & (g > bch + 20)).mean())
    return green > 0.15


def labels_for_frame(
    ram: np.ndarray,
    screen: np.ndarray,
    profile,
    *,
    scroll_x: int = 0,
) -> list[str]:
    lines: list[str] = []
    player_box = None
    px = int(ram[profile.player_x_addr]) if profile.player_x_addr >= 0 else 0
    py = int(ram[profile.player_y_addr]) if profile.player_y_addr >= 0 else 0
    if px > 0 or py > 0:
        player_box = clip_box(Box(px, py, profile.player_w, profile.player_h))
        if player_box is not None:
            lines.append(yolo_line(0, player_box))

    for cluster in cluster_sprites(parse_oam(ram)):
        box = cluster.box
        if box.y2 < 64 or box.w < 8 or box.h < 8:
            continue
        if box.w > 48 or box.h > 48:
            continue
        if player_box is not None and (
            box.iou(player_box) > 0.10 or box.center_distance(player_box) < 12
        ):
            continue
        kind = OamPerception._cluster_kind(cluster, screen)
        if kind == "item":
            cls = 3
        elif _koopa_like(cluster, screen):
            cls = 9
        else:
            cls = 1
        clipped = clip_box(box)
        if clipped is not None:
            lines.append(yolo_line(cls, clipped))

    blocks: list[Box] = []
    for box in OamPerception._detect_blocks(screen):
        if player_box is not None and box.iou(player_box) > 0.1:
            continue
        clipped = clip_box(box)
        if clipped is not None:
            blocks.append(clipped)
            lines.append(yolo_line(2, clipped))

    for box in detect_pipes(screen):
        lines.append(yolo_line(4, box))
    ground, pits = detect_floor(screen, profile.ground_y)
    for box in ground:
        lines.append(yolo_line(6, box))
    for box in pits:
        lines.append(yolo_line(5, box))
    for box in detect_goal(screen, goal_x=profile.goal_x, scroll_x=scroll_x):
        lines.append(yolo_line(7, box))
    for box in detect_coins(screen):
        # 问号块里的黄色 ? 不是 coin。与 block 重叠的候选直接丢弃。
        if any(box.iou(b) > 0.15 for b in blocks):
            continue
        lines.append(yolo_line(8, box))
    return lines
