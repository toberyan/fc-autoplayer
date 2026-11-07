"""关卡序列：把 GameProfile 从“单个 1-1”提升为可复用的 LevelSpec 列表。

每个 LevelSpec 只描述“这一关怎么判定开始/终点/一命”，不写按键；控制器
（solver / rules / Laya+guard）负责操作。这样 1-1、1-2、其他游戏的关卡
可以复用同一运行流程：

    observe -> progress/lives/goal -> controller -> next LevelSpec

当前 OneLifeSolver 仍是逐关离线的安全规划器；它证明 1-1 卡在 world x=1552
的 gap（所有候选掉命/掉屏），因此 runner 会在一命/未过关时立即停止并报告，
不会把“继续重开”伪装成通关。
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

from fca.act.buttons import pack
from fca.config import _parse_boot
from fca.contracts import GameProfile
from fca.solver import OneLifeSolver

_REPO = Path(__file__).resolve().parents[2]
_DEFAULT = _REPO / "configs/games.toml"


@dataclass(frozen=True)
class LevelSpec:
    id: str
    level: str
    goal: str
    goal_x: int | None = None
    level_addr: int = -1
    expected_level: int = -1
    target_level: int = -1
    boot: tuple = ()
    advance_bits: int | None = None


def load_levels(game: str, path: str | Path | None = None) -> list[LevelSpec]:
    p = Path(path or os.environ.get("FCA_GAMES", _DEFAULT)).expanduser()
    with open(p, "rb") as f:
        data = tomllib.load(f)
    raw = data.get(game)
    if not isinstance(raw, dict):
        raise KeyError(f"未知游戏 {game!r}")
    levels = raw.get("levels")
    if not levels:
        # 没有 levels 的旧配置仍然可用：退化成单关。
        return [LevelSpec(
            id=str(raw.get("level", game)),
            level=str(raw.get("level", "")),
            goal=str(raw.get("goal", "")),
            goal_x=int(raw["goal_x"]) if "goal_x" in raw else None,
            level_addr=int(raw.get("level_addr", -1)),
        )]
    out: list[LevelSpec] = []
    for item in levels:
        if not isinstance(item, dict):
            continue
        out.append(LevelSpec(
            id=str(item.get("id", item.get("level", ""))),
            level=str(item.get("level", "")),
            goal=str(item.get("goal", raw.get("goal", ""))),
            goal_x=int(item["goal_x"]) if "goal_x" in item else None,
            level_addr=int(item.get("level_addr", raw.get("level_addr", -1))),
            expected_level=int(item.get("expected_level", -1)),
            target_level=int(item.get("target_level", raw.get("target_level", -1))),
            boot=tuple(_parse_boot(s) for s in item.get("boot", [])),
            advance_bits=(
                pack(item["advance_bits"]) if isinstance(item["advance_bits"], str)
                else int(item["advance_bits"])
            ) if "advance_bits" in item else None,
        ))
    return out


@dataclass
class LevelOutcome:
    id: str
    cleared: bool
    one_life: bool
    max_world_x: float
    lives_start: int
    lives_final: int
    failure: str
    probes: int
    elapsed_s: float
    goal_reached: bool = False
    level_value: int = -1
    life_lost: bool = False
    planning_failed: bool = False

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "cleared": self.cleared,
            "one_life": self.one_life,
            "max_world_x": self.max_world_x,
            "lives_start": self.lives_start,
            "lives_final": self.lives_final,
            "failure": self.failure,
            "probes": self.probes,
            "elapsed_s": self.elapsed_s,
            "goal_reached": self.goal_reached,
            "level_value": self.level_value,
            "life_lost": self.life_lost,
            "planning_failed": self.planning_failed,
        }


class LevelRunner:
    """跨关卡复用同一控制器；one_life=True 时任何掉命/未清关立即停止。"""

    def __init__(
        self,
        profile: GameProfile,
        levels: list[LevelSpec],
        *,
        max_frames: int = 1700,
        block_frames: int = 45,
        horizon: int = 150,
        one_life: bool = True,
        quiet: bool = False,
    ) -> None:
        self.profile = profile
        self.levels = levels
        self.max_frames = int(max_frames)
        self.block_frames = int(block_frames)
        self.horizon = int(horizon)
        self.one_life = bool(one_life)
        self.quiet = bool(quiet)

    def run(self) -> list[LevelOutcome]:
        out: list[LevelOutcome] = []
        for spec in self.levels:
            if spec.goal_x is None:
                out.append(LevelOutcome(
                    id=spec.id, cleared=False, one_life=False,
                    max_world_x=0.0, lives_start=-1, lives_final=-1,
                    failure="goal_x not configured", probes=0, elapsed_s=0.0,
                    planning_failed=True,
                ))
                break
            boot = spec.boot or self.profile.boot
            p = replace(
                self.profile,
                level=spec.level or self.profile.level,
                goal=spec.goal or self.profile.goal,
                goal_x=spec.goal_x,
                level_addr=spec.level_addr if spec.level_addr >= 0 else self.profile.level_addr,
                level_value=(spec.expected_level if spec.expected_level >= 0
                             else self.profile.level_value),
                target_level=(spec.target_level if spec.target_level >= 0
                              else self.profile.target_level),
                boot=list(boot),
                advance_bits=spec.advance_bits or self.profile.advance_bits,
            )
            solver = OneLifeSolver(
                p,
                max_frames=self.max_frames,
                horizon=self.horizon,
                block_frames=self.block_frames,
                stop_world_x=0,          # 跨关卡流程以自己的 goal_x 为停止点
                quiet=self.quiet,
            )
            r = solver.run()
            res = LevelOutcome(
                id=spec.id,
                cleared=bool(r.get("level_clear")),
                one_life=bool(r.get("one_life")) and
                (not self.one_life or int(r.get("lives_final", -1)) >= int(r.get("lives_start", -1))),
                max_world_x=float(r.get("max_world_x", 0.0)),
                lives_start=int(r.get("lives_start", -1)),
                lives_final=int(r.get("lives_final", -1)),
                failure=str(r.get("failure", "")),
                probes=int(r.get("probes", 0)),
                elapsed_s=float(r.get("elapsed_s", 0.0)),
                goal_reached=bool(r.get("goal_reached", False)),
                level_value=int(r.get("transition_level", -1)),
                life_lost=bool(r.get("life_lost", False)),
                planning_failed=bool(r.get("planning_failed", False)),
            )
            out.append(res)
            if self.one_life and (not res.one_life or not res.cleared):
                break
            if not res.cleared:
                break
        return out
