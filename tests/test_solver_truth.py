"""C2/C3/C4：字典序排序、接受/停滞判定、存活确认、stats 键。全部脱 ROM。"""
import pytest

from fca.config import load_profile
from fca.solver import (
    ALIVE_CONFIRM_FRAMES,
    ALIVE_MISS_FRAMES,
    STUCK_PLANS,
    OneLifeSolver,
    _ram_world_x,
)

LIVES_ADDR = 0x075A
X_ADDR = 0x03AD
SCROLL_X_ADDR = 0x071C
SCROLL_PAGE_ADDR = 0x071A

STATS_KEYS = {
    "processed", "probes", "max_world_x", "final_world_x", "lives_start",
    "lives_final", "start_level", "life_lost", "planning_failed", "one_life",
    "goal_reached", "transition_level", "level_clear", "failure", "elapsed_s",
    "regress_plans", "alive_confirmed",
}


def _solver(**kw) -> OneLifeSolver:
    s = OneLifeSolver(load_profile("supermario"), **kw)
    s._candidates()      # 建立 _primary（旧排序键用过它）
    return s


def _cand(idx, *, x_commit, world_x=None, dead=False, dead_frame=-1,
          max_world_x=None, x=None, y=176, lost_life=False) -> dict:
    world_x = x_commit if world_x is None else world_x
    return {
        "candidate": idx,
        "x": x_commit if x is None else x,
        "y": y,
        "max_x": world_x,
        "world_x": world_x,
        "max_world_x": world_x if max_world_x is None else max_world_x,
        "lives": 3,
        "min_lives": 3,
        "lost_life": lost_life,
        "done": False,
        "frames": 45,
        "dead": dead,
        "dead_frame": dead_frame,
        "dead_reason": "fell" if dead else "",
        "x_commit": x_commit,
        "y_commit": y,
        "on_ground_commit": True,
    }


class _Pkt:
    """_scan_alive 需要的帧：只要 ram。"""

    def __init__(self, lives: int) -> None:
        self.ram = [0] * 0x0800
        self.ram[LIVES_ADDR] = int(lives) & 0xFF


def _feed(lives_seq):
    pkts = [_Pkt(v) for v in lives_seq]
    it = iter(pkts)
    return lambda: next(it)


# ---------- C2：字典序 ----------

def test_choose_prefers_alive_over_dead():
    s = _solver()
    alive = _cand(0, x_commit=100)
    dead = _cand(1, x_commit=900, dead=True, dead_frame=30)
    assert s._choose([dead, alive]) is alive


def test_choose_returns_none_when_all_dead():
    s = _solver()
    dead_a = _cand(0, x_commit=100, dead=True, dead_frame=10)
    dead_b = _cand(1, x_commit=200, dead=True, dead_frame=40)
    assert s._choose([dead_a, dead_b]) is None
    assert s._choose([]) is None


def test_choose_orders_by_x_commit_not_max_world_x():
    s = _solver()
    # 远处但执行终点更近（horizon 内冲得远，commit 帧没到那儿）
    far = _cand(0, x_commit=120, world_x=900, max_world_x=1500)
    near = _cand(1, x_commit=140, world_x=140, max_world_x=200)
    assert s._choose([far, near]) is near


def test_choose_same_commit_uses_world_x():
    s = _solver()
    a = _cand(0, x_commit=100, world_x=100)
    b = _cand(1, x_commit=100, world_x=130)
    assert s._choose([a, b]) is b


# ---------- C3：接受 / 停滞 ----------

def test_judge_plan_all_dead_none():
    s = _solver()
    streak, why = s._judge_plan(None, 1552.0, 0)
    assert streak == 0
    assert why == "all candidates dead at wx=1552"


def test_judge_plan_all_dead_flag():
    s = _solver()
    dead = _cand(0, x_commit=900, dead=True, dead_frame=30)
    _streak, why = s._judge_plan(dead, 1552.0, 2)
    assert why.startswith("all candidates dead")


def test_judge_plan_accepts_regression():
    # 先退后助跑：x_commit 小于当前 world x 也必须被接受
    s = _solver()
    back = _cand(0, x_commit=1500)
    streak, why = s._judge_plan(back, 1552.0, 0)
    assert why == ""
    assert streak == 1


def test_judge_plan_resets_on_progress():
    s = _solver()
    fwd = _cand(0, x_commit=1560)
    streak, why = s._judge_plan(fwd, 1552.0, 3)
    assert (streak, why) == (0, "")


def test_judge_plan_stuck_at_five():
    s = _solver()
    back = _cand(0, x_commit=1500)
    streak = 0
    for i in range(STUCK_PLANS - 1):
        streak, why = s._judge_plan(back, 1552.0, streak)
        assert why == "", f"第 {i + 1} 次未前进不应判 stuck"
        assert streak == i + 1
    streak, why = s._judge_plan(back, 1552.0, streak)
    assert why == "stuck: 5 consecutive non-advancing plans"
    assert streak == STUCK_PLANS
    assert STUCK_PLANS == 5


# ---------- C4：存活确认 ----------

def test_scan_alive_confirms():
    s = _solver()
    scan = s._scan_alive(_feed([3] * ALIVE_CONFIRM_FRAMES),
                         lives_addr=LIVES_ADDR, start_lives=3,
                         player_present=lambda pkt: True)
    assert scan["alive_confirmed"] is True
    assert scan["failure"] == ""
    assert scan["frames"] == ALIVE_CONFIRM_FRAMES
    assert scan["lives_final"] == 3
    assert ALIVE_CONFIRM_FRAMES == 200


def test_scan_alive_life_loss():
    s = _solver()
    seq = [3] * 150 + [2] * 60
    scan = s._scan_alive(_feed(seq), lives_addr=LIVES_ADDR, start_lives=3,
                         player_present=lambda pkt: True)
    assert scan["alive_confirmed"] is False
    assert scan["failure"] == "death after stop"
    assert scan["frames"] == 151
    assert scan["lives_final"] == 2


def test_scan_alive_player_gone():
    s = _solver()
    scan = s._scan_alive(_feed([3] * ALIVE_CONFIRM_FRAMES),
                         lives_addr=LIVES_ADDR, start_lives=3,
                         player_present=lambda pkt: False)
    assert scan["alive_confirmed"] is False
    assert scan["failure"] == "death after stop"
    assert scan["frames"] == ALIVE_MISS_FRAMES
    assert ALIVE_MISS_FRAMES == 12


def test_scan_alive_box_rule_disabled():
    # goal_reached / level_clear 时（player_present=None）只认 $075A
    s = _solver()
    scan = s._scan_alive(_feed([3] * ALIVE_CONFIRM_FRAMES),
                         lives_addr=LIVES_ADDR, start_lives=3,
                         player_present=None)
    assert scan["alive_confirmed"] is True


def test_scan_alive_player_callback_error_counts_as_missing():
    s = _solver()

    def boom(_pkt):
        raise RuntimeError("oam")

    scan = s._scan_alive(_feed([3] * 40), lives_addr=LIVES_ADDR, start_lives=3,
                         player_present=boom)
    assert scan["alive_confirmed"] is False
    assert scan["frames"] == ALIVE_MISS_FRAMES


# ---------- stats ----------

def test_result_stats_has_new_keys():
    s = _solver()
    stats = s._result_stats(3, 1.234)
    assert STATS_KEYS <= set(stats)
    assert stats["regress_plans"] == 0
    assert stats["alive_confirmed"] is False      # 没确认过不许为真
    assert stats["one_life"] is False             # 存活确认前 one_life 不得假绿


def test_one_life_requires_alive_confirmation():
    s = _solver()
    s.alive_confirmed = True
    stats = s._result_stats(0, 0.0)
    assert stats["one_life"] is True
    s.life_lost = True
    assert s._result_stats(0, 0.0)["one_life"] is False


def test_regress_plans_counted_in_stats():
    s = _solver()
    s.regress_plans = 4
    assert s._result_stats(0, 0.0)["regress_plans"] == 4


# ---------- 构造约束 ----------

def test_block_frames_over_horizon_raises():
    with pytest.raises(ValueError):
        OneLifeSolver(load_profile("supermario"), block_frames=200, horizon=150)
    s = OneLifeSolver(load_profile("supermario"), block_frames=45, horizon=150)
    assert s.commit_frames == 45


def test_ram_world_x():
    p = load_profile("supermario")
    ram = [0] * 0x0800
    ram[X_ADDR] = 40
    ram[SCROLL_X_ADDR] = 0x20
    ram[SCROLL_PAGE_ADDR] = 1
    assert _ram_world_x(ram, p) == float(40 + 0x20 + 256)
