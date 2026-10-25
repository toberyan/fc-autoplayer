from fca.contracts import ActionCommand, Box, GameProfile, Policy


def test_box_geometry():
    a = Box(0, 0, 10, 10)
    b = Box(5, 5, 10, 10)
    assert a.cx == 5 and a.x2 == 10 and a.bottom == 10
    assert 0.14 < a.iou(b) < 0.15
    assert a.iou(Box(20, 20, 5, 5)) == 0.0


def test_action_command_validation():
    ActionCommand(0, 0)
    ActionCommand(255, 6)
    for bad in (-1, 256):
        try:
            ActionCommand(bad, 1)
        except ValueError:
            pass
        else:
            raise AssertionError("bits 越界应报错")
    try:
        ActionCommand(1, -1)
    except ValueError:
        pass
    else:
        raise AssertionError("ttl 为负应报错")


def test_policy_defaults():
    p = Policy()
    assert p.target == "advance_right" and p.risk == "normal"
    assert not p.use_item and not p.needs_review


def test_game_profile_boot_frames():
    gp = GameProfile(name="x", rom="/tmp/x.nes")
    assert gp.boot_frames == 0
