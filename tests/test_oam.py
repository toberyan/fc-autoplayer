import numpy as np

from fca.contracts import Box
from fca.perceive.oam import (
    GroundEstimator,
    OamPerception,
    cluster_sprites,
    find_player_cluster,
    parse_oam,
)


def _oam_with_player() -> np.ndarray:
    ram = np.zeros(256, dtype=np.uint8)
    entries = [
        (176, 0x20, 0, 40), (176, 0x21, 0, 48),
        (184, 0x22, 0, 40), (184, 0x23, 0, 48),
        (192, 0x24, 0, 40), (192, 0x25, 0, 48),
        (200, 0x26, 0, 40), (200, 0x27, 0, 48),
    ]
    for i, (y, tile, attr, x) in enumerate(entries):
        ram[i * 4:i * 4 + 4] = [y, tile, attr, x]
    return ram


def _screen_with_pit() -> np.ndarray:
    sky = np.array([92, 148, 252], dtype=np.uint8)
    ground = np.array([120, 80, 40], dtype=np.uint8)
    img = np.tile(sky, (240, 256, 1))
    img[208:240, 0:128] = ground
    img[208:240, 192:256] = ground
    return img


def test_parse_and_cluster_player():
    sprites = parse_oam(_oam_with_player())
    assert len(sprites) == 8
    clusters = cluster_sprites(sprites)
    assert len(clusters) == 1
    assert clusters[0].box == Box(40, 176, 16, 32)
    assert clusters[0].count == 8
    assert find_player_cluster(clusters, start=(40, 176)) is clusters[0]


def test_ground_estimator_pit_and_wall():
    ge = GroundEstimator(ground_y=208)
    box = Box(40, 176, 16, 32)
    est = ge.estimate(_screen_with_pit(), box)
    assert est.on_ground
    assert est.ground_ahead_t == 4       # 玩家在列 3，前方列 4..7 是地面
    assert est.pit_ahead_t == 4          # 列 8..11 是坑
    assert est.wall_ahead_t == 0
    assert est.tile_map is not None
    assert est.tile_map.shape == (30, 32)


def test_ground_estimator_ignores_black_hud():
    """SMB 左上角黑色 HUD 不能把天空色带偏。"""
    img = _screen_with_pit()
    img[0:24, :] = 0  # HUD 黑底
    est = GroundEstimator(ground_y=208).estimate(img, Box(40, 176, 16, 32))
    assert est.ground_ahead_t == 4
    assert est.pit_ahead_t == 4


def test_ground_estimator_black_pit():
    """SMB 的坑可能显示为黑色，也应算 void。"""
    img = _screen_with_pit()
    img[208:240, 128:192] = 0
    est = GroundEstimator(ground_y=208).estimate(img, Box(40, 176, 16, 32))
    assert est.pit_ahead_t > 0
    assert est.wall_ahead_t == 0


def test_oam_perception_end_to_end():
    screen = _screen_with_pit()
    p = OamPerception(ground_y=208, player_start=(40, 176))
    pf = p.update(_oam_with_player(), screen, frame_id=7)
    assert pf.frame_id == 7
    assert pf.player is not None
    assert pf.player.box.x == 40
    assert pf.player.on_ground
    assert pf.ground_ahead_t == 4
    assert pf.pit_ahead_t == 4
    assert pf.source == "oam+frame"
    assert pf.entities == []
