"""把 PerceptionFrame 转成 Laya 吃的 WorldState。"""
from __future__ import annotations

from fca.contracts import PerceptionFrame
from fca.encode.state import Entity as TextEntity
from fca.encode.state import PlayerState as TextPlayer
from fca.encode.state import WorldState


def to_world_state(
    pf: PerceptionFrame,
    *,
    game: str,
    level: str,
    lives: int,
    elapsed_s: int,
    goal: str,
    recent_actions: list[str] | None = None,
    deaths: int = 0,
    form: str = "small",
    player_desc: str = "",
) -> WorldState | None:
    """没有玩家框时返回 None；调用方应保持上一份 policy/状态。"""
    p = pf.player
    if p is None or p.box is None:
        return None
    entities = [
        TextEntity(
            kind=e.kind,
            dx=e.box.cx - p.box.cx,
            dy=e.box.cy - p.box.cy,
            w=int(round(e.box.w)),
            h=int(round(e.box.h)),
            vx=e.vx,
            conf=e.conf,
        )
        for e in pf.entities
    ]
    return WorldState(
        game=game,
        level=level,
        lives=lives,
        elapsed_s=elapsed_s,
        goal=goal,
        player=TextPlayer(
            form=form, on_ground=p.on_ground, facing="right" if p.facing >= 0 else "left",
            vx=p.vx, invincible=p.invincible,
        ),
        entities=entities,
        run_ahead_t=pf.ground_ahead_t,
        hole_ahead_t=pf.pit_ahead_t,
        pit_distance_t=pf.pit_distance_t,
        wall_distance_t=pf.wall_distance_t,
        recent_actions=list(recent_actions or []),
        deaths=deaths,
        player_desc=player_desc,
    )
