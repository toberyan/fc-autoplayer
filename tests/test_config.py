from fca.act.buttons import pack
from fca.config import load_profile, load_profiles


def test_smb_profile():
    p = load_profile("supermario")
    assert p.name.startswith("Super Mario")
    assert p.mapper == 0
    assert p.ground_y == 208
    assert p.player_min_height == 24
    assert p.player_start == (40.0, 176.0)
    assert p.player_x_addr == 0x03AD and p.player_y_addr == 0x03B8
    assert p.boot_frames == 273
    assert p.boot[1].bits == pack("start")
    assert p.boot[1].frames == 3


def test_profiles_nonempty():
    assert "supermario" in load_profiles()
