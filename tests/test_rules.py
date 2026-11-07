from fca.act.buttons import Button, pack
from fca.contracts import Box, Entity, PerceptionFrame, PlayerState, Policy
from fca.decide.rules import RuleController


def _pf(frame_id: int, x: float, *, on_ground: bool = True, pit: int = 0,
        wall: int = 0, pit_distance: int = 0,
        wall_distance: int = 0) -> PerceptionFrame:
    return PerceptionFrame(
        frame_id=frame_id,
        player=PlayerState(box=Box(x, 176, 16, 32), on_ground=on_ground),
        pit_ahead_t=pit,
        pit_distance_t=pit_distance,
        wall_ahead_t=wall,
        wall_distance_t=wall_distance,
    )


def test_pit_jump_has_priority():
    d = RuleController().step(_pf(10, 40, pit=2))
    assert d.reason == "pit_jump"
    assert d.command.bits == pack(Button.A, Button.RIGHT)


def test_run_up_reserves_distance():
    rc = RuleController()
    d = rc.step(_pf(10, 40, pit=2, pit_distance=4))
    assert d.reason == "run_up"
    assert d.command.bits == pack(Button.RIGHT)
    d2 = rc.step(_pf(11, 56, pit=2, pit_distance=1))
    assert d2.reason == "pit_jump"


def test_jump_plan_overrides():
    rc = RuleController()
    rc.policy.jump_plan = "jump_now"
    d = rc.step(_pf(10, 40, pit=2, pit_distance=5))
    assert d.reason == "pit_jump"
    rc2 = RuleController()
    rc2.policy.jump_plan = "back_up"
    d2 = rc2.step(_pf(11, 40, pit=2, pit_distance=5))
    assert d2.reason == "back_up"
    assert d2.command.bits == pack(Button.LEFT)


def test_run_right_without_hazard():
    d = RuleController().step(_pf(10, 40))
    assert d.reason == "advance_right"
    assert d.command.bits == pack(Button.RIGHT)


def test_stuck_backs_up_then_jumps():
    rc = RuleController(stuck_frames=5, back_frames=12)
    reasons = []
    for i in range(6):
        reasons.append(rc.step(_pf(i, 40)).reason)
    assert "stuck_backup" in reasons
    # 后退阶段结束后必须出现 jump_hold（触发帧 5，后退到 17，跳跃到 29）
    assert "jump_hold" in [rc.step(_pf(20, 39)).reason,
                           rc.step(_pf(21, 39)).reason]


def test_no_player_holds():
    d = RuleController().step(PerceptionFrame(frame_id=1, player=None))
    assert d.reason == "no_player"
    assert d.command.bits == 0


def test_enemy_jump_uses_policy_risk():
    pf = PerceptionFrame(
        frame_id=10,
        player=PlayerState(box=Box(40, 176, 16, 32), on_ground=True),
        entities=[Entity("enemy_walker", Box(72, 184, 16, 16))],
    )
    normal = RuleController()
    normal.policy.risk = "normal"       # 48px：敌人中心 80，玩家中心 48 → dx=32
    assert normal.step(pf).reason == "enemy_jump"

    rush = RuleController()
    rush.policy.risk = "rush"           # 32px：dx=32 仍在边缘，但用 31px 验证不触发
    pf2 = PerceptionFrame(
        frame_id=10,
        player=PlayerState(box=Box(40, 176, 16, 32), on_ground=True),
        entities=[Entity("enemy_walker", Box(80, 184, 16, 16))],
    )
    assert rush.step(pf2).reason == "advance_right"


def test_advance_bits_profile():
    rc = RuleController(advance_bits=pack(Button.RIGHT, Button.B))
    d = rc.step(_pf(10, 40))
    assert d.reason == "advance_right"
    assert d.command.bits == pack(Button.RIGHT, Button.B)


def test_stomp_close_enemy():
    pf = PerceptionFrame(
        frame_id=10,
        player=PlayerState(box=Box(40, 176, 16, 32), on_ground=True),
        entities=[Entity("enemy_walker", Box(58, 184, 16, 16))],
    )
    assert RuleController().step(pf).reason == "stomp"


def test_item_jump_and_collect():
    pf = PerceptionFrame(
        frame_id=10,
        player=PlayerState(box=Box(40, 176, 16, 32), on_ground=True),
        entities=[Entity("item", Box(56, 140, 16, 16))],
    )
    assert RuleController().step(pf).reason == "item_jump"
    pf2 = PerceptionFrame(
        frame_id=10,
        player=PlayerState(box=Box(40, 176, 16, 32), on_ground=True),
        entities=[Entity("item", Box(58, 180, 16, 16))],
    )
    assert RuleController().step(pf2).reason == "item_collect"


def test_block_hit():
    pf = PerceptionFrame(
        frame_id=10,
        player=PlayerState(box=Box(40, 176, 16, 32), on_ground=True),
        entities=[Entity("block", Box(62, 146, 16, 16))],
    )
    assert RuleController().step(pf).reason == "block_hit"


def test_projectile_dodge():
    pf = PerceptionFrame(
        frame_id=10,
        player=PlayerState(box=Box(40, 176, 16, 32), on_ground=True),
        entities=[Entity("projectile", Box(58, 168, 8, 8))],
    )
    assert RuleController().step(pf).reason == "dodge"


def test_expired_laya_action_is_ignored():
    rc = RuleController()
    rc.policy = Policy(action="run_right", action_p=0.9, action_conf=0.9,
                       expires_frame=50)
    d = rc.step(_pf(100, 40))
    assert d.reason != "laya_run"
    assert d.reason == "advance_right"


def test_expired_policy_target_does_not_retreat():
    rc = RuleController()
    rc.policy = Policy(target="retreat", expires_frame=5)
    assert rc.step(_pf(10, 40)).reason == "advance_right"


def test_expired_policy_jump_plan_does_not_block_pit():
    rc = RuleController()
    rc.policy = Policy(jump_plan="back_up", expires_frame=5)
    assert rc.step(_pf(10, 40, pit=2, pit_distance=1)).reason == "pit_jump"


def test_pit_behind_forbids_backup():
    rc = RuleController(stuck_frames=5, back_frames=12)
    rc._last_x = 40.0
    rc._stuck = 99
    pf = _pf(10, 40)
    pf.pit_behind_t = 1
    d = rc.step(pf)
    assert d.reason == "stuck_jump_no_backup"
