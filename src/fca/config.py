"""GameProfile 加载。使用 TOML（Python 3.11+ 标准库 tomllib），避免 YAML 依赖。"""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

from fca.act.buttons import pack
from fca.contracts import BootStep, GameProfile

_REPO = Path(__file__).resolve().parents[2]
_DEFAULT = _REPO / "configs/games.toml"


def _parse_boot(raw: dict) -> BootStep:
    bits_raw = raw.get("bits", 0)
    bits = pack(bits_raw) if isinstance(bits_raw, str) else int(bits_raw)
    return BootStep(
        wait=int(raw.get("wait", 0)),
        bits=bits,
        frames=int(raw.get("frames", 0)),
    )


def load_profiles(path: str | Path | None = None) -> dict[str, GameProfile]:
    p = Path(path or os.environ.get("FCA_GAMES", _DEFAULT)).expanduser()
    with open(p, "rb") as f:
        data = tomllib.load(f)
    profiles: dict[str, GameProfile] = {}
    for key, raw in data.items():
        if not isinstance(raw, dict) or "rom" not in raw:
            continue
        start = raw.get("player_start")
        profiles[key] = GameProfile(
            name=str(raw.get("name", key)),
            rom=str(Path(os.path.expanduser(str(raw["rom"])))),
            mapper=int(raw.get("mapper", -1)),
            goal=str(raw.get("goal", "")),
            level=str(raw.get("level", "")),
            lives=int(raw.get("lives", 3)),
            player_desc=str(raw.get("player_desc", "player")),
            progress=str(raw.get("progress", "max_x")),
            ground_y=int(raw.get("ground_y", 208)),
            player_min_height=int(raw.get("player_min_height", 0)),
            player_start=(float(start[0]), float(start[1])) if start and len(start) >= 2 else None,
            player_x_addr=int(raw.get("player_x_addr", -1)),
            player_y_addr=int(raw.get("player_y_addr", -1)),
            scroll_x_addr=int(raw.get("scroll_x_addr", -1)),
            scroll_page_addr=int(raw.get("scroll_page_addr", -1)),
            lives_addr=int(raw.get("lives_addr", -1)),
            level_addr=int(raw.get("level_addr", -1)),
            level_value=int(raw.get("level_value", -1)),
            target_level=int(raw.get("target_level", -1)),
            goal_x=int(raw.get("goal_x", 0)),
            player_w=int(raw.get("player_w", 16)),
            player_h=int(raw.get("player_h", 32)),
            advance_bits=(
                pack(raw["advance_bits"]) if isinstance(raw.get("advance_bits"), str)
                else int(raw.get("advance_bits", 0))
            ),
            wall_jump=bool(raw.get("wall_jump", True)),
            boot=[_parse_boot(step) for step in raw.get("boot", [])],
            action_overrides={str(k): int(v) for k, v in raw.get("action_overrides", {}).items()},
        )
    return profiles


def load_profile(name: str, path: str | Path | None = None) -> GameProfile:
    profiles = load_profiles(path)
    if name not in profiles:
        raise KeyError(f"未知游戏 {name!r}；可用：{sorted(profiles)}")
    return profiles[name]
