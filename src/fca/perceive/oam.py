"""OAM/帧差感知基线。

用途：
  - M3 在不训练 YOLO 的前提下让规则快环有输入；
  - 给 YOLO 自动标注提供 sprite 真值；
  - 作为视觉路失效时的回退。

OAM 页约定：多数 NES 游戏把 64 个 sprite 的影子表放在 CPU $0200-$02FF，
每项 4 字节 (y, tile, attr, x)。这不是所有游戏都成立，所以 `OamPerception`
只作为 baseline，跨游戏主路径仍是视觉。

几何字段（on_ground / ground_ahead_t / pit_ahead_t / wall_ahead_t）用画面
底部条带和天空色做启发式估计。它不依赖 RAM，能直接喂给 P100/P80 规则。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from fca.contracts import Box, Entity, PerceptionFrame, PlayerState

OAM_BASE = 0x200
OAM_BYTES = 0x100


@dataclass(frozen=True)
class OamSprite:
    index: int
    y: int
    tile: int
    attr: int
    x: int

    @property
    def palette(self) -> int:
        return self.attr & 0x03

    @property
    def flip_h(self) -> bool:
        return bool(self.attr & 0x40)

    @property
    def flip_v(self) -> bool:
        return bool(self.attr & 0x80)

    @property
    def behind_bg(self) -> bool:
        return bool(self.attr & 0x20)

    @property
    def box(self) -> Box:
        return Box(float(self.x), float(self.y), 8.0, 8.0)


@dataclass(frozen=True)
class OamCluster:
    sprites: tuple[OamSprite, ...]

    @property
    def box(self) -> Box:
        x = min(s.x for s in self.sprites)
        y = min(s.y for s in self.sprites)
        x2 = max(s.x + 8 for s in self.sprites)
        y2 = max(s.y + 8 for s in self.sprites)
        return Box(float(x), float(y), float(x2 - x), float(y2 - y))

    @property
    def tiles(self) -> tuple[int, ...]:
        return tuple(s.tile for s in self.sprites)

    @property
    def count(self) -> int:
        return len(self.sprites)


@dataclass
class GroundEstimate:
    on_ground: bool = True
    ground_ahead_t: int = 0
    pit_ahead_t: int = 0
    pit_distance_t: int = 0
    pit_behind_t: int = 0
    wall_ahead_t: int = 0
    wall_distance_t: int = 0
    tile_map: np.ndarray | None = None


def parse_oam(ram: np.ndarray, *, include_hidden: bool = False) -> list[OamSprite]:
    """把 256B OAM 页或 2KB CPU RAM 解析成 sprite 列表。"""
    arr = np.asarray(ram, dtype=np.uint8).reshape(-1)
    if arr.size >= OAM_BASE + OAM_BYTES:
        arr = arr[OAM_BASE:OAM_BASE + OAM_BYTES]
    if arr.size != OAM_BYTES:
        raise ValueError(f"OAM 需要 256 字节，得到 {arr.size}")

    sprites: list[OamSprite] = []
    for i in range(64):
        y, tile, attr, x = (int(v) for v in arr[i * 4:i * 4 + 4])
        if not include_hidden:
            if y >= 0xEF or x >= 0xF8:
                continue
            if y == 0 and x == 0 and tile == 0:
                continue
        sprites.append(OamSprite(index=i, y=y, tile=tile, attr=attr, x=x))
    return sprites


def cluster_sprites(sprites: list[OamSprite], gap: int = 8) -> list[OamCluster]:
    """把相邻 8x8 sprite 合并成 16x16/16x32 实体。O(n^2)，n<=64。"""
    remaining = list(range(len(sprites)))
    clusters: list[OamCluster] = []
    while remaining:
        seed = remaining.pop(0)
        group = [seed]
        changed = True
        while changed:
            changed = False
            for idx in list(remaining):
                s = sprites[idx]
                if any(
                    abs(s.x - sprites[m].x) <= gap and abs(s.y - sprites[m].y) <= gap
                    for m in group
                ):
                    group.append(idx)
                    remaining.remove(idx)
                    changed = True
        group.sort()
        clusters.append(OamCluster(tuple(sprites[i] for i in group)))
    return clusters


def find_player_cluster(
    clusters: list[OamCluster],
    *,
    previous: Box | None = None,
    start: tuple[float, float] | None = None,
    hud_height: int = 64,
    max_distance: float = 48.0,
    min_height: int = 0,
    strict_start: bool = False,
) -> OamCluster | None:
    candidates = [
        c for c in clusters
        if c.box.y2 > hud_height and c.box.w >= 8 and c.box.h >= 8
    ]
    if min_height > 0:
        tall = [c for c in candidates if c.box.h >= min_height]
        if tall:
            candidates = tall
    if not candidates:
        return None
    if strict_start and start is not None:
        sx, sy = start
        best = min(candidates, key=lambda c: ((c.box.x - sx) ** 2 + (c.box.y - sy) ** 2) ** 0.5)
        dist = ((best.box.x - sx) ** 2 + (best.box.y - sy) ** 2) ** 0.5
        return best if dist <= 32 else None
    if previous is not None:
        best = min(candidates, key=lambda c: c.box.center_distance(previous))
        if best.box.center_distance(previous) <= max_distance:
            return best
    if start is not None:
        sx, sy = start
        best = min(candidates, key=lambda c: ((c.box.x - sx) ** 2 + (c.box.y - sy) ** 2) ** 0.5)
        if ((best.box.x - sx) ** 2 + (best.box.y - sy) ** 2) ** 0.5 <= 32:
            return best
        if strict_start:
            return None
    # 初始帧：选最靠下、同高度最靠左的 cluster。对 SMB 这种玩家从左侧出场的
    # 游戏成立；其他游戏用 GameProfile.player_start 覆盖。
    return max(candidates, key=lambda c: (c.box.y2, -c.box.x))


class GroundEstimator:
    """用底部条带和天空色估计可站立地面、坑、墙。"""

    def __init__(
        self,
        *,
        ground_y: int = 208,
        tile: int = 16,
        sky_color: tuple[int, int, int] | None = None,
        sky_tol: int = 90,
    ) -> None:
        self.ground_y = int(ground_y)
        self.tile = int(tile)
        self.sky_color = np.asarray(sky_color, dtype=np.int16) if sky_color else None
        self.sky_tol = int(sky_tol)

    def _sky(self, screen: np.ndarray) -> np.ndarray:
        if self.sky_color is not None:
            return self.sky_color
        # SMB 左上角是黑色 HUD；取上半部主色（采样步长 4）才是天空。
        patch = screen[24:96, 32:224:4, :3].reshape(-1, 3)
        if patch.size == 0:
            return np.zeros(3, dtype=np.int16)
        colors, counts = np.unique(patch, axis=0, return_counts=True)
        return colors[int(counts.argmax())].astype(np.int16)

    def support_at(self, screen: np.ndarray, player_box: Box | None,
                   tolerance: int = 4) -> bool:
        """脚底正下方是否有支撑。用于区分“站在平台上”和“悬空/上升”。"""
        if player_box is None:
            return False
        img = np.asarray(screen)
        if img.ndim != 3 or img.shape[2] < 3:
            return False
        h, w = img.shape[:2]
        y2 = int(round(player_box.y2))
        if y2 < 0 or y2 >= h:
            return False
        x1 = max(0, min(w, int(player_box.x)))
        x2 = max(x1 + 1, min(w, int(player_box.x2)))
        y1 = y2
        y2b = min(h, y2 + max(1, int(tolerance)))
        patch = img[y1:y2b, x1:x2, :3].astype(np.int16)
        if patch.size == 0:
            return False
        sky = self._sky(img)
        dist = np.abs(patch - sky[None, None, :]).sum(axis=2)
        solid = (dist > self.sky_tol) & (patch.max(axis=2) >= 32)
        return bool(solid.mean() > 0.5)

    def estimate(self, screen: np.ndarray, player_box: Box | None) -> GroundEstimate:
        img = np.asarray(screen)
        if img.ndim != 3 or img.shape[2] < 3:
            return GroundEstimate()
        h, w = img.shape[:2]
        sky = self._sky(img)
        gy = min(self.ground_y, max(0, h - 16))
        strip = img[gy:min(h, gy + 16), :, :3].astype(np.int16)
        if strip.size == 0:
            return GroundEstimate()
        dist = np.abs(strip - sky[None, None, :]).sum(axis=2)
        # SMB 的坑有时是黑色而不是天空蓝；天空色或极暗都算 void。
        void_mask = (dist < self.sky_tol) | (strip.max(axis=2) < 32)
        col_void = void_mask.mean(axis=0)
        solid_px = col_void < 0.5

        ncols = w // self.tile
        if ncols == 0:
            return GroundEstimate()
        col_solid = np.array([
            solid_px[c * self.tile:(c + 1) * self.tile].mean() > 0.5
            for c in range(ncols)
        ])

        player_col = 0
        on_ground = True
        if player_box is not None:
            player_col = int(np.clip(player_box.cx // self.tile, 0, ncols - 1))
            on_ground = self.support_at(screen, player_box)

        ahead = 0
        for c in range(player_col + 1, min(ncols, player_col + 9)):
            if col_solid[c]:
                ahead += 1
            else:
                break

        pit = 0
        pit_start = 0
        for c in range(player_col + 1, min(ncols, player_col + 9)):
            if not col_solid[c]:
                if pit_start == 0:
                    pit_start = c - player_col
                pit += 1
            elif pit:
                break

        # 后退方向也要看：贴着坑边后退会直接掉下去（SMB 1-1 smoke 实测）。
        pit_behind = 0
        for c in range(player_col - 1, max(-1, player_col - 9), -1):
            if not col_solid[c]:
                pit_behind += 1
            else:
                break

        wall = 0
        wall_start = 0
        if player_box is not None:
            y1 = int(np.clip(player_box.y, 0, h - 1))
            y2 = int(np.clip(player_box.y2, y1 + 1, h))
            for c in range(player_col + 1, min(ncols, player_col + 5)):
                block = img[y1:y2, c * self.tile:(c + 1) * self.tile, :3].astype(np.int16)
                if block.size == 0:
                    break
                d = np.abs(block - sky[None, None, :]).sum(axis=2)
                solid = (d > self.sky_tol) & (block.max(axis=2) >= 32)
                if solid.mean() > 0.5:
                    if wall_start == 0:
                        wall_start = c - player_col
                    wall += 1
                else:
                    break

        # 粗略 tile map：1=实体，2=底部空洞。它只用于调试/规则扩展，暂不替代 YOLO。
        h8, w8 = h // 8, w // 8
        tile_map = None
        if h8 and w8:
            tiles = img[:h8 * 8, :w8 * 8, :3].reshape(h8, 8, w8, 8, 3).mean(axis=(1, 3))
            tdist = np.abs(tiles.astype(np.int16) - sky[None, None, :]).sum(axis=2)
            solid_tile = (tdist > self.sky_tol) & (tiles.max(axis=2) >= 32)
            tile_map = np.where(solid_tile, 1, 0).astype(np.uint8)
            if h8 >= 2:
                bottom_void = tile_map[-2:] == 0
                tile_map[-2:][bottom_void] = 2

        return GroundEstimate(
            on_ground=on_ground,
            ground_ahead_t=ahead,
            pit_ahead_t=pit,
            pit_distance_t=pit_start,
            pit_behind_t=pit_behind,
            wall_ahead_t=wall,
            wall_distance_t=wall_start,
            tile_map=tile_map,
        )


class OamPerception:
    """OAM + 底部画面的基线感知器。"""

    def __init__(
        self,
        *,
        ground_y: int = 208,
        player_start: tuple[float, float] | None = None,
        player_min_height: int = 0,
        sky_color: tuple[int, int, int] | None = None,
        hud_height: int = 64,
        player_ram_addr: tuple[int, int] | None = None,
        player_size: tuple[int, int] = (16, 32),
        scroll_addr: tuple[int, int] | None = None,
    ) -> None:
        self.ground = GroundEstimator(ground_y=ground_y, sky_color=sky_color)
        self.player_start = player_start
        self.player_min_height = int(player_min_height)
        self.hud_height = int(hud_height)
        self.player_ram_addr = player_ram_addr
        self.player_size = (int(player_size[0]), int(player_size[1]))
        self.scroll_addr = scroll_addr
        self._prev_player: Box | None = None
        self._prev_world_x: float | None = None
        self._prev_frame_id = -1
        self._prev_entities: list[Entity] = []
        self._facing = 1
        self._next_id = 1

    @staticmethod
    def _cluster_kind(cluster: OamCluster, screen: np.ndarray | None) -> str:
        """小簇/红色像素占比高 → 道具；其余按敌人处理。

        SMB 的蘑菇是红色，Goomba 是棕色，Mario 已被玩家框排除。这个启发式
        只用于让规则层有 item 实体；真正的多类识别仍应交给 YOLO 权重。
        """
        if cluster.box.w <= 8 and cluster.box.h <= 8:
            return "item"
        if screen is not None:
            b = cluster.box
            x1, y1 = max(0, int(b.x)), max(0, int(b.y))
            x2, y2 = min(screen.shape[1], int(b.x2)), min(screen.shape[0], int(b.y2))
            patch = screen[y1:y2, x1:x2, :3]
            if patch.size and patch.shape[0] >= 6:
                h = patch.shape[0]
                red = lambda p: (((p[:, :, 0] > 150) & (p[:, :, 1] < 120)
                                  & (p[:, :, 2] < 120)).mean())
                # 蘑菇：红帽 + 米色底；Goomba 整体红棕，底部也红。
                if red(patch[: h // 2]) > 0.18 and red(patch[h // 2:]) < 0.12:
                    return "item"
        return "enemy_walker"

    @staticmethod
    def _detect_pipes(screen: np.ndarray) -> list[Box]:
        """绿色竖条水管。YOLO pipe 样本不足时的实时兜底。"""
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
            out.append(Box(float(x), float(y), float(w), float(h)))
        return out

    @staticmethod
    def _detect_blocks(screen: np.ndarray) -> list[Box]:
        """问号箱/砖块的颜色检测（16×16 橙色块）。

        这是视觉启发式，不是 YOLO；用于让规则层有 block 实体并让窗口可见。
        多类 YOLO 权重训练好后应替换它。
        """
        rgb = screen[:, :, :3]
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        mask = ((r > 170) & (g > 70) & (g < 190) & (b < 100)).astype(np.uint8)
        n, _labels, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
        out: list[Box] = []
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if not (8 <= w <= 24 and 8 <= h <= 24 and area >= 50):
                continue
            # 地面砖层在 y>=200；问号箱/空中砖块在其上方。
            if y >= 200:
                continue
            out.append(Box(float(x), float(y), float(w), float(h)))
        return out

    def reset(self) -> None:
        self._prev_player = None
        self._prev_world_x = None
        self._prev_frame_id = -1
        self._prev_entities.clear()
        self._facing = 1
        self._next_id = 1

    def update(
        self,
        ram: np.ndarray,
        screen: np.ndarray | None = None,
        frame_id: int = 0,
    ) -> PerceptionFrame:
        prev_player = self._prev_player
        clusters = cluster_sprites(parse_oam(ram))
        anchor = None
        if self.player_ram_addr is not None:
            xa, ya = self.player_ram_addr
            arr = np.asarray(ram, dtype=np.uint8).reshape(-1)
            if arr.size > max(xa, ya) >= 0:
                px, py = float(arr[xa]), float(arr[ya])
                if px > 0 or py > 0:
                    anchor = (px, py)

        player_cluster = None
        if anchor is not None:
            # RAM 锚点直接给出玩家框；OAM 只用于敌人/道具。这比“用锚点选簇”
            # 稳，因为玩家跳跃时 OAM 簇会拆成 1~12 个 sprite。
            player_box = Box(anchor[0], anchor[1], float(self.player_size[0]),
                             float(self.player_size[1]))
        else:
            player_cluster = find_player_cluster(
                clusters, previous=prev_player, start=self.player_start,
                hud_height=self.hud_height, min_height=self.player_min_height,
            )
            player_box = player_cluster.box if player_cluster is not None else None

        scroll_x = 0
        if self.scroll_addr is not None:
            arr = np.asarray(ram, dtype=np.uint8).reshape(-1)
            sx, sp = self.scroll_addr
            if arr.size > max(sx, sp) >= 0:
                scroll_x = int(arr[sx]) + 256 * int(arr[sp])

        dt = (int(frame_id) - self._prev_frame_id
              if self._prev_frame_id >= 0 else 1)
        dt = max(1, dt)
        world_x = player_box.x + scroll_x if player_box is not None else None
        vx = 0.0
        if world_x is not None and self._prev_world_x is not None:
            vx = (world_x - self._prev_world_x) / dt
            if abs(vx) > 0.15:
                self._facing = 1 if vx > 0 else -1
        self._prev_world_x = world_x

        ground = GroundEstimate()
        if screen is not None:
            ground = self.ground.estimate(screen, player_box)
        vy = 0.0
        if prev_player is not None and player_box is not None:
            vy = (player_box.y2 - prev_player.y2) / dt
        if screen is not None:
            support = self.ground.support_at(screen, player_box)
        else:
            support = bool(player_box is not None and
                           player_box.y2 >= self.ground.ground_y - 2)
        on_ground = bool(support and vy >= -0.5)

        player = None
        if player_box is not None:
            player = PlayerState(
                box=player_box, vx=vx, vy=vy,
                on_ground=on_ground, facing=self._facing,
            )
        self._prev_player = player_box
        self._prev_frame_id = int(frame_id)

        entities: list[Entity] = []
        used: set[int] = set()
        for cluster in clusters:
            if cluster is player_cluster:
                continue
            if cluster.box.y2 < self.hud_height:
                continue
            if player_box is not None and (
                cluster.box.iou(player_box) > 0.10
                or cluster.box.center_distance(player_box) < 12
            ):
                continue
            best_idx, best_dist = -1, 28.0
            for idx, prev in enumerate(self._prev_entities):
                if idx in used:
                    continue
                d = cluster.box.center_distance(prev.box)
                if d < best_dist:
                    best_idx, best_dist = idx, d
            if best_idx >= 0:
                prev = self._prev_entities[best_idx]
                used.add(best_idx)
                evx = 0.5 * (cluster.box.cx - prev.box.cx)
                track_id = prev.track_id
                age = prev.age + 1
            else:
                evx = 0.0
                track_id = self._next_id
                self._next_id += 1
                age = 0
            kind = self._cluster_kind(cluster, screen)
            entities.append(Entity(
                kind=kind, box=cluster.box, vx=evx, conf=1.0,
                track_id=track_id, age=age,
            ))
        if screen is not None:
            for box in self._detect_blocks(screen):
                if player_box is not None and box.iou(player_box) > 0.1:
                    continue
                entities.append(Entity(kind="block", box=box, conf=1.0))
            for box in self._detect_pipes(screen):
                if player_box is not None and box.iou(player_box) > 0.1:
                    continue
                entities.append(Entity(kind="pipe", box=box, conf=1.0))
        self._prev_entities = entities

        return PerceptionFrame(
            frame_id=int(frame_id),
            player=player,
            entities=entities,
            tile_map=ground.tile_map,
            scroll_x=scroll_x,
            ground_ahead_t=ground.ground_ahead_t,
            pit_ahead_t=ground.pit_ahead_t,
            pit_distance_t=ground.pit_distance_t,
            pit_behind_t=ground.pit_behind_t,
            wall_ahead_t=ground.wall_ahead_t,
            wall_distance_t=ground.wall_distance_t,
            source="oam+frame" if screen is not None else "oam",
            meta={"sprites": sum(c.count for c in clusters), "oam_clusters": len(clusters)},
        )
