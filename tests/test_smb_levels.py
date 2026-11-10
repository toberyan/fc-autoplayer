"""SMB 32 关 marker 表与 campaign manifest 生成器。"""
from __future__ import annotations

import json

import pytest

from fca.games.smb import (
    LEVELS_PER_WORLD, WORLDS, smb_level, smb_levels, start_marker, target_marker,
)
from scripts.gen_campaign import main as gen_main


def test_32_levels_and_marker_encoding():
    levels = smb_levels()
    assert len(levels) == WORLDS * LEVELS_PER_WORLD == 32
    assert len({lv.id for lv in levels}) == 32
    # 实测表，不是 (world<<4)|(level*2) 公式：1-4 的起点是 4（不是 6），
    # 2-2 是 18（17 是过场），7-2 是 98，8-4 是 115。
    assert [(lv.id, lv.start_marker, lv.target_marker) for lv in levels[:4]] == [
        ("1-1", 0, 1), ("1-2", 2, 3), ("1-3", 3, 4), ("1-4", 4, 16),
    ]
    assert smb_level(2, 1).start_marker == 16
    assert smb_level(2, 2).start_marker == 18
    assert smb_level(7, 2).start_marker == 98
    assert smb_level(8, 4).start_marker == 115
    # 8-4 的终点 marker 还没有实测值，必须显式 -1（不能拿公式凑数）。
    assert smb_level(8, 4).target_marker == -1
    assert smb_level(1, 1).verified and smb_level(1, 2).verified
    assert smb_level(1, 3).verified
    assert not smb_level(1, 4).verified
    assert start_marker(1, 1) == 0
    assert target_marker(1, 4) == 16


@pytest.mark.parametrize("world,level", [(0, 1), (9, 1), (1, 0), (1, 5)])
def test_level_bounds(world, level):
    with pytest.raises(ValueError):
        start_marker(world, level)


def test_generate_32_campaign(tmp_path):
    out = tmp_path / "campaign.json"
    assert gen_main(["--out", str(out), "--model-pattern",
                     "models/smb/{id}.npz"]) == 0
    data = json.loads(out.read_text())
    assert data["game"] == "supermario"
    assert len(data["levels"]) == 32
    assert data["levels"][0] == {
        "id": "1-1", "model": "models/smb/1-1.npz", "target_level": 1,
        "start_marker": 0, "start_x": 40, "start_y": 176,
    }
    assert data["levels"][-1]["id"] == "8-4"
    assert data["levels"][-1]["target_level"] == -1
