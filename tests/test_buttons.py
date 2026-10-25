from fca.act.buttons import Button, describe, pack, unpack
from fca.act.macros import MacroPlayer, Pulse


def test_pack_unpack():
    assert pack("right") == 1 << 7
    assert pack("a") == 1
    assert pack("right", "a") == 129
    assert pack("start,right") == (1 << 3) | (1 << 7)
    assert unpack(129) == ("a", "right")
    assert describe(0) == "none"
    assert Button.A == 0 and Button.RIGHT == 7


def test_macro_player_ticks():
    mp = MacroPlayer()
    mp.play("jump_hold")
    assert [mp.tick() for _ in range(5)] == [1, 1, 1, 1, 0]
    assert not mp.busy

    mp.play("jump_right")
    frames = [mp.tick() for _ in range(13)]
    assert frames[:4] == [129] * 4
    assert frames[4:12] == [128] * 8
    assert frames[12] == 0


def test_pulse_validation():
    try:
        Pulse(1, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("frames=0 应报错")
