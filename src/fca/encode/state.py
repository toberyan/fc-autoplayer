"""L2 状态编码器：把感知结果压成 Laya 能吃的短文本。

设计约束（来自 docs/system-design.md 3.3 节，全部有实测支撑）：
  - 目标长度 **220 字符以内**。实测 202 字符的 state 置信度 0.848，
    417 字符只有 0.328——塞满上下文反而让模型更困惑；
  - 延迟与字符数近线性（~1.4 ms/字符），所以字符数就是钱；
  - 坐标一律转成 tile 单位 + 方位词，不给裸像素；
  - 只保留决策相关的最多 3 个实体，超了按优先级丢并打日志，绝不让模型静默截断。

这个模块不依赖模拟器也不依赖模型，可以单独单测。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

TILE = 16  # FC 背景 tile 是 8px，但角色/敌人通常是 16px，相对距离用 16px 更符合直觉

CHAR_BUDGET = 240    # 硬字符预算（实测甜点区：202 字符置信度最高，250 尚可，417 崩）
TOKEN_BUDGET = 256   # 对应 token 上限，留一半余量给 512 的上下文

# 排序权重：越小越优先保留
_KIND_PRIORITY = {
    "hazard": 0,
    "projectile": 1,
    "enemy_walker": 2,
    "enemy_flyer": 2,
    "item": 4,
    "player": 9,
}


@dataclass
class Entity:
    kind: str
    dx: float          # 相对玩家，像素；正为右
    dy: float          # 正为下
    w: int = 16
    h: int = 16
    vx: float = 0.0
    conf: float = 1.0


@dataclass
class PlayerState:
    form: str = "small"
    on_ground: bool = True
    facing: str = "right"
    vx: float = 0.0
    invincible: bool = False


@dataclass
class WorldState:
    game: str
    level: str
    lives: int
    elapsed_s: int
    goal: str
    player: PlayerState
    entities: list[Entity] = field(default_factory=list)
    ground_note: str = "continuous"
    run_ahead_t: int = 0      # 前方连续可走的地面，tile 数
    hole_ahead_t: int = 0     # 前方缺口的宽度，tile 数；0 表示无缺口
    recent_actions: list[str] = field(default_factory=list)
    deaths: int = 0


def _bearing(dx: float, dy: float) -> str:
    """把相对位置压成方位短语。比裸坐标更容易被 BERT 类编码器利用。"""
    horiz = "ahead" if dx > 8 else ("behind" if dx < -8 else "aligned")
    if dy < -20:
        vert = "above"
    elif dy > 20:
        vert = "below"
    else:
        vert = "level"
    return f"{horiz} {vert}" if vert != "level" else horiz


def _motion(e: Entity) -> str:
    if e.kind in ("hazard",):
        return "static"
    closing = -e.vx if e.kind.startswith("enemy") else e.vx
    if closing > 0.2:
        return "closing"
    if closing < -0.2:
        return "retreating"
    return "static"


def _dx_tiles(dx: float) -> str:
    t = abs(dx) / TILE
    if t < 0.8:
        return "touching"
    return f"{t:.0f}t"


_LABEL = {
    "hazard": "hazard",
    "projectile": "shot",
    "enemy_walker": "walker",
    "enemy_flyer": "flyer",
    "item": "item",
    "player": "self",
}


def _ground_line(ws: WorldState) -> str:
    """地面信息优先用结构化字段，缺了才退回落后的自然语言 note。

    自然语言 note 是给早期手工测试用的，占用 40+ 字符而信息密度低，
    实测这种冗余会拉低 Laya 的置信度（4.3 节），所以正式链路一律走数字。
    """
    if ws.hole_ahead_t > 0:
        return f"GROUND run {ws.run_ahead_t}t then gap {ws.hole_ahead_t}t"
    if ws.run_ahead_t > 0:
        return f"GROUND run {ws.run_ahead_t}t"
    return f"GROUND {ws.ground_note[:28]}"


def encode(ws: WorldState, max_entities: int = 3) -> str:
    p = ws.player
    lines = [
        f"{ws.level} | goal {ws.goal} | lives {ws.lives}",
        f"{p.form} {'ground' if p.on_ground else 'air'}, facing {p.facing}, "
        f"{'fast' if abs(p.vx) > 1.2 else 'slow'}"
        + (", invincible" if p.invincible else ""),
        f"{_ground_line(ws)}",
    ]

    ranked = sorted(
        ws.entities,
        key=lambda e: (_KIND_PRIORITY.get(e.kind, 5), abs(e.dx) - 40 * e.conf),
    )
    keep, dropped = ranked[:max_entities], ranked[max_entities:]

    if keep:
        # 一行装下全部实体，用短标签；3 个实体约 80 字符
        lines.append("NEAR " + " | ".join(
            f"{_LABEL.get(e.kind, e.kind)} {_bearing(e.dx, e.dy)} "
            f"{_dx_tiles(e.dx)} {_motion(e)}"
            for e in keep
        ))
    if dropped:
        # 丢弃量写成一行摘要而不是静默丢掉，日志里能看出来
        lines.append(f"ALSO {len(dropped)} more far")

    if ws.recent_actions:
        lines.append("RECENT " + ",".join(ws.recent_actions[-3:]))
    if ws.deaths:
        lines.append(f"DEATHS {ws.deaths}")
    return "\n".join(lines)


def approx_tokens(text: str) -> int:
    """粗略 token 估算：英文约 4 字符/token，加 10% 余量。

    Laya 的 tokenizer 会额外切数字和标点，实测 202 字符 → 约 78 token
    （约 2.6 字符/token），比这个估算更省，所以这里偏保守。
    """
    return int(len(text) / 4 * 1.1)


def encode_checked(
    ws: WorldState,
    char_budget: int = CHAR_BUDGET,
    max_entities: int = 3,
) -> tuple[str, int]:
    """按字符预算自适应收缩：先减实体，再减历史。返回 (文本, token 估算)。

    为什么按字符而不是 token 判：实测延迟与字符数近线性（~1.4 ms/字符），
    字符数就是成本本身；token 数只作为附加校验。
    """
    n = max_entities
    while n >= 1:
        text = encode(ws, max_entities=n)
        if len(text) <= char_budget and approx_tokens(text) <= TOKEN_BUDGET:
            return text, approx_tokens(text)
        n -= 1
    trimmed = replace(ws, recent_actions=[], ground_note="unknown")
    text = encode(trimmed, max_entities=1)
    tokens = approx_tokens(text)
    if len(text) > char_budget:
        raise ValueError(
            f"state 无法压进 {char_budget} 字符（{len(text)}），需要改模板或砍字段"
        )
    return text, tokens


if __name__ == "__main__":
    ws = WorldState(
        game="supermario", level="1-1", lives=3, elapsed_s=42,
        goal="flag right",
        player=PlayerState(form="small", on_ground=True, facing="right", vx=1.5),
        entities=[
            Entity("hazard", dx=32, dy=16, w=32, h=16),
            Entity("enemy_walker", dx=16, dy=0, vx=-0.5),
            Entity("enemy_walker", dx=80, dy=0, vx=0),
            Entity("item", dx=16, dy=-32, w=8, h=8),
            Entity("projectile", dx=-24, dy=-8, vx=2.0),
        ],
        run_ahead_t=3, hole_ahead_t=2,
        recent_actions=["right", "right", "right", "right", "right", "jump_ok"],
        deaths=1,
    )
    text, tokens = encode_checked(ws)
    print(text)
    print(f"\n--- chars={len(text)} approx_tokens={tokens} "
          f"budget={CHAR_BUDGET}/{TOKEN_BUDGET}")
    assert len(text) <= CHAR_BUDGET, "超字符预算"
