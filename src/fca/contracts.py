"""跨层数据契约。

这些类型是 kernel / perceive / decide / act 之间的唯一接口。任何一层都不应
直接传递另一层的内部结构；尤其不要把 nes-py 的 env 或 torch 的 tensor 泄漏到
其他层。

坐标约定：
  - 屏幕坐标系，原点在左上角，x 向右，y 向下。
  - Box 的 x/y 是左上角，w/h 是宽高，单位像素。
  - Entity 的 vx/vy 是世界速度（像素/帧），不是相对玩家的速度。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Box:
    """轴对齐矩形，屏幕像素坐标。"""

    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.h

    @property
    def bottom(self) -> float:
        return self.y2

    def iou(self, other: "Box") -> float:
        ix1, iy1 = max(self.x, other.x), max(self.y, other.y)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        union = self.w * self.h + other.w * other.h - inter
        return inter / union if union > 0 else 0.0

    def center_distance(self, other: "Box") -> float:
        return ((self.cx - other.cx) ** 2 + (self.cy - other.cy) ** 2) ** 0.5


@dataclass
class Entity:
    """感知到的一个实体。kind 使用跨游戏范畴，而不是具体游戏名。"""

    kind: str
    box: Box
    vx: float = 0.0
    vy: float = 0.0
    conf: float = 1.0
    track_id: int = -1
    age: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "box": [self.box.x, self.box.y, self.box.w, self.box.h],
            "vx": round(self.vx, 2),
            "vy": round(self.vy, 2),
            "conf": round(self.conf, 3),
            "track_id": self.track_id,
        }


@dataclass
class PlayerState:
    box: Box | None = None
    vx: float = 0.0
    vy: float = 0.0
    on_ground: bool = True
    facing: int = 1          # +1 右，-1 左
    invincible: bool = False


@dataclass
class PerceptionFrame:
    """一帧结构化感知结果。screen/tile_map 可以是 numpy 数组。"""

    frame_id: int
    timestamp: float = 0.0
    screen: Any = None
    player: PlayerState | None = None
    entities: list[Entity] = field(default_factory=list)
    tile_map: Any = None
    scroll_x: int = 0
    scroll_dx: int = 0
    ground_ahead_t: int = 0
    pit_ahead_t: int = 0
    pit_distance_t: int = 0
    pit_behind_t: int = 0
    wall_ahead_t: int = 0
    wall_distance_t: int = 0
    source: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionCommand:
    """写给内核的一帧按键命令。

    ttl 是“还允许保持多少帧”。内核每帧递减，到 0 自动松键，防止快环挂掉后
    角色一直按着某个键。
    """

    bits: int = 0
    ttl: int = 6
    macro: str = ""
    apply_at: int = 0

    def __post_init__(self) -> None:
        if not 0 <= int(self.bits) <= 255:
            raise ValueError(f"bits 必须在 0..255，得到 {self.bits!r}")
        if int(self.ttl) < 0:
            raise ValueError(f"ttl 不能为负，得到 {self.ttl!r}")


@dataclass
class Policy:
    """慢环输出，不是按键。快环读取这些字段调整自己的阈值。"""

    target: str = "advance_right"
    risk: str = "normal"
    jump_plan: str = "auto"
    jump_p: float = 0.0
    jump_conf: float = 0.0
    action: str = ""
    action_p: float = 0.0
    action_conf: float = 0.0
    use_item: bool = False
    take_pipe: bool = False
    stuck_fix: str = "wait"
    intent_p: float = 0.0
    intent_conf: float = 0.0
    risk_p: float = 0.0
    risk_conf: float = 0.0
    source: str = "rules"
    needs_review: bool = False
    observed_frame: int = 0
    expires_frame: int = 0
    updated_at: float = 0.0


@dataclass
class BootStep:
    """启动序列的一步：先等 wait 帧，再按住 bits 共 frames 帧。"""

    wait: int = 0
    bits: int = 0
    frames: int = 0


@dataclass
class GameProfile:
    """每款游戏的最小适配信息。跨游戏系统不是“零配置”，而是配置集中在这里。"""

    name: str
    rom: str
    mapper: int = -1
    goal: str = ""
    level: str = ""
    lives: int = 3
    player_desc: str = "player"
    progress: str = "max_x"
    ground_y: int = 208
    player_min_height: int = 0
    player_start: tuple[float, float] | None = None
    # 可选 RAM 锚点：只用于 OAM 跟踪校验，不作为跨游戏主感知。
    player_x_addr: int = -1
    player_y_addr: int = -1
    scroll_x_addr: int = -1
    scroll_page_addr: int = -1
    lives_addr: int = -1
    level_addr: int = -1
    level_value: int = -1
    target_level: int = -1
    goal_x: int = 0
    player_w: int = 16
    player_h: int = 32
    advance_bits: int = 0        # 0 表示默认 RIGHT；SMB 用 right+B 跑步
    wall_jump: bool = True
    boot: list[BootStep] = field(default_factory=list)
    action_overrides: dict[str, int] = field(default_factory=dict)

    @property
    def boot_frames(self) -> int:
        return sum(s.wait + s.frames for s in self.boot)


@dataclass
class FramePacket:
    """内核回给主控的一帧：画面 + RAM + 元数据。"""

    frame_id: int
    episode: int
    done: bool
    screen: Any
    ram: Any
    timestamp: float = 0.0
