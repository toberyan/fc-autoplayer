import tomllib
from pathlib import Path

import numpy as np

from fca.levels import load_levels
from fca.perceive.labels import detect_coins, detect_floor, detect_pipes


def _screen() -> np.ndarray:
    img = np.zeros((240, 256, 3), dtype=np.uint8)
    img[:, :] = (92, 148, 252)  # sky
    img[200:, :, :] = (180, 80, 40)  # brick floor
    img[200:, 120:152, :] = (92, 148, 252)  # pit
    img[176:208, 40:72, :] = (40, 160, 60)  # pipe
    img[190:198, 180:188, :] = (240, 200, 40)  # coin
    return img


def test_pipe_floor_pit_coin_labels():
    img = _screen()
    pipes = detect_pipes(img)
    assert pipes and pipes[0].x == 40 and pipes[0].w == 32
    ground, pits = detect_floor(img, 208)
    assert ground and pits
    assert any(p.x <= 120 < p.x2 for p in pits)
    coins = detect_coins(img)
    assert coins and coins[0].x == 180


def test_level_config_sequence():
    levels = load_levels("supermario")
    ids = [lv.id for lv in levels]
    assert ids[:2] == ["1-1", "1-2"]
    assert levels[0].goal_x == 2900
    assert levels[0].expected_level == 0
    assert levels[1].goal_x is None
    assert levels[1].expected_level == 2   # 1-2 起点实测 marker=2
    assert levels[1].target_level == 3     # 1-2 清关 -> 1-3


def test_level_12_actions_use_down_not_select():
    """1-2 需要下管；0x04 是 Select，Down 必须是 0x20，下加右是 0xA0。"""
    raw = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "configs/games.toml").read_text(
            encoding="utf-8"
        )
    )
    lv12 = next(l for l in raw["supermario"]["levels"] if l["id"] == "1-2")
    actions = {int(a, 0) for a in lv12["actions"]}
    assert 0x20 in actions and 0xA0 in actions
    assert 0x04 not in actions and 0x84 not in actions


def test_level_13_death_mode_is_lives():
    from fca.route import load_level_entry
    spec = load_level_entry("supermario", "1-3")
    assert spec["death_mode"] == "lives"
