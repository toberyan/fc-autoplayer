import numpy as np

from fca.contracts import Box
from fca.decide.rules import RuleController
from fca.perceive.oam import GroundEstimator, OamPerception


def _screen() -> np.ndarray:
    sky = np.array([92, 148, 252], dtype=np.uint8)
    ground = np.array([120, 80, 40], dtype=np.uint8)
    img = np.tile(sky, (240, 256, 1))
    img[208:240, :] = ground
    return img


def _ram(player_x: int, player_y: int, enemy: bool = False) -> np.ndarray:
    ram = np.zeros(0x800, dtype=np.uint8)
    ram[0x03AD] = player_x
    ram[0x03B8] = player_y
    if enemy:
        for i, (x, y) in enumerate([(72, 184), (80, 184), (72, 192), (80, 192)]):
            ram[0x200 + i * 4:0x200 + i * 4 + 4] = [y, 0, 0, x]
    return ram


def test_foot_support_rejects_airborne():
    ge = GroundEstimator(ground_y=208)
    img = _screen()
    assert ge.support_at(img, Box(40, 176, 16, 32))
    assert not ge.support_at(img, Box(40, 120, 16, 32))

    img[176:208, 40:56] = (120, 80, 40)
    assert ge.support_at(img, Box(40, 144, 16, 32))


def test_pit_and_offscreen_are_not_grounded():
    ge = GroundEstimator(ground_y=208)
    img = _screen()
    img[208:240, 40:56] = (92, 148, 252)
    assert not ge.support_at(img, Box(40, 176, 16, 32))
    assert not ge.support_at(img, Box(40, 208, 16, 32))
    assert not GroundEstimator(ground_y=208).estimate(
        img, Box(40, 176, 16, 32)).on_ground


def test_vertical_velocity_and_grounded_state():
    p = OamPerception(ground_y=208, player_ram_addr=(0x03AD, 0x03B8),
                      player_size=(16, 32))
    img = _screen()
    pf = p.update(_ram(40, 176), img, frame_id=10)
    assert pf.player is not None
    assert pf.player.on_ground
    assert pf.player.vy == 0

    pf = p.update(_ram(40, 168), img, frame_id=11)
    assert pf.player is not None
    assert not pf.player.on_ground
    assert pf.player.vy < 0

    pf = p.update(_ram(40, 176), img, frame_id=12)
    assert pf.player is not None
    assert pf.player.on_ground
    assert pf.player.vy > 0


def test_oam_enemy_kind_reaches_rules():
    p = OamPerception(ground_y=208, player_ram_addr=(0x03AD, 0x03B8),
                      player_size=(16, 32))
    pf = p.update(_ram(40, 176, enemy=True), _screen(), frame_id=10)
    assert pf.entities
    assert pf.entities[0].kind == "enemy_walker"
    assert RuleController().step(pf).reason == "enemy_jump"
