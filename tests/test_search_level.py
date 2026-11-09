"""``fca.search.search_level()`` 的纯逻辑单测（不 import nes-py、不读 ROM）。

覆盖：参数校验、直行达标清关、全灭失败（诊断字段）、deadline、max_frames、
父指针链重建无损（segments 总帧数 == total_frames 且回放能复现同一终点）。
"""
from __future__ import annotations

import time

import pytest

from fca.search import (
    DEFAULT_ACTIONS,
    LevelResult,
    _Ctx,
    _LevelNode,
    _dy_sign,
    _expand_level,
    _fp_front_dynamic,
    chain_segments,
    search_level,
)
from tests.fake_env import FakeEnv


def _script(n=60, *, clear_at=30, lives_from=None, floor_at=None):
    """x 每帧 +2；第 clear_at 帧起 $0760 变 1；floor_at 起 y 掉到 250（掉出画面）。"""
    out = []
    for i in range(n):
        y = 176
        if floor_at is not None and i >= floor_at:
            y = 250
        f = {"x": 40 + 2 * i, "y": y, "scroll": 0, "lives": 2,
             "level0": 0, "level1": 1 if i >= clear_at else 0}
        if lives_from is not None and i >= lives_from:
            f["lives"] = 1
        out.append(f)
    return out


def _run(env_kwargs=None, **kw):
    env = FakeEnv(_script(**(env_kwargs or {"clear_at": 30})))
    args = dict(goal_x=100, target_level=1, beam=4, step=2, max_frames=200,
                macro_rewind=False)
    args.update(kw)
    return search_level(env, env.dump_state(), **args)


# ---------- 参数校验 ----------

@pytest.mark.parametrize("kw", [
    {"beam": 0}, {"step": 0}, {"max_frames": 1, "step": 2},
    {"target_level": -1}, {"level_addr": -1}, {"actions": ()},
    {"fingerprint": "nope"},
])
def test_param_validation(kw):
    env = FakeEnv(_script())
    args = dict(goal_x=100, target_level=1, beam=4, step=2)
    args.update(kw)
    with pytest.raises(ValueError):
        search_level(env, env.dump_state(), **args)


# ---------- 成功 ----------

def test_goal_x_optional_accepts_marker_without_x_gate():
    """goal_x=-1：只认关卡号变化，不要求 x 先到某个位置。"""
    res = _run(env_kwargs={"clear_at": 10}, goal_x=-1, target_level=1)
    assert res.level_clear is True
    assert res.end_x < 100


def test_straight_run_clears_when_marker_changes_past_goal():
    res = _run()
    assert isinstance(res, LevelResult)
    assert res.level_clear is True
    assert res.end_x >= 100


def test_dynamic_fingerprint_clears_on_tiny_script():
    res = _run(fingerprint="dynamic")
    assert isinstance(res, LevelResult)
    assert res.level_clear is True
    assert res.total_frames <= 32
    assert res.total_frames == sum(f for _, f in res.segments)
    assert res.lives_start == res.lives_final == 2
    assert res.stuck_x == res.end_x
    # 关卡号在第 30 帧变，x=100 在第 30 帧达成（40+2*30=100）
    assert res.total_frames <= 32


def test_marker_change_before_goal_does_not_count():
    """关卡号变化时还没到 goal_x：不能判成功（任务书 C1 的双条件）。"""
    res = _run(goal_x=1000, max_frames=80)
    assert res.level_clear is False
    assert res.stuck_x > 0


def test_parent_chain_rebuild_is_lossless():
    """segments 相邻同 bits 必须合并，且总帧数 = total_frames；重放能复现终点。"""
    res = _run(beam=4)
    segs = res.segments
    assert all(segs[i][0] != segs[i + 1][0] for i in range(len(segs) - 1))
    assert all(f >= 1 for _, f in segs)
    env = FakeEnv(_script())
    for bits, frames in segs:
        for _ in range(frames):
            env.step(bits)
    rv = env.ram_values([0x03AD])
    assert int(rv[0]) == res.end_x                 # 重放到同一帧 → 同一个 x


# ---------- 失败诊断 ----------

def test_all_dead_reports_top5():
    """掉出画面（y>=240 连续 3 帧）后全灭：失败且带诊断。"""
    res = _run({"clear_at": 999, "floor_at": 4}, goal_x=10000, max_frames=200)
    assert res.level_clear is False
    assert res.top5 and len(res.top5) <= 5
    assert all(len(t) == 3 for t in res.top5)
    assert res.last_best_x


def test_life_loss_kills_branch():
    res = _run({"clear_at": 999, "lives_from": 3}, goal_x=10000, max_frames=200)
    assert res.level_clear is False
    assert res.lives_final == 2          # 掉命的分支全被剪掉，没有一个活到最后


def test_deadline_fails_fast():
    env = FakeEnv(_script())
    res = search_level(env, env.dump_state(), goal_x=10000, target_level=1, beam=4,
                       step=2, deadline=time.monotonic() - 1.0, macro_rewind=False)
    assert res.level_clear is False
    assert res.layers == 0


def test_max_frames_stops():
    res = _run(goal_x=10000, max_frames=20)
    assert res.level_clear is False
    assert res.total_frames <= 20


# ---------- 动作集与事件 ----------

def test_default_actions_are_the_seven_bits():
    assert DEFAULT_ACTIONS == (0x00, 0x80, 0x82, 0x81, 0x83, 0x40, 0x42)


def test_progress_callback_runs():
    calls = []
    _run(progress=lambda *a: calls.append(a))
    assert calls == [] or all(len(c) == 4 for c in calls)


def test_chain_segments_merges_and_skips_empty():
    class L:              # 最小 link 替身
        def __init__(self, parent, bits, frames):
            self.parent, self.bits, self.frames = parent, bits, frames

    a = L(None, 0x82, 2)
    b = L(a, 0x82, 4)
    c = L(b, 0x00, 0)
    assert chain_segments(c) == [[0x82, 6]]


def test_clear_and_life_loss_same_frame_is_not_clear():
    env = FakeEnv(_script(clear_at=1, lives_from=1))
    res = search_level(
        env, env.dump_state(), goal_x=-1, target_level=1,
        beam=1, step=1, max_frames=5, macro_rewind=False,
    )
    assert res.level_clear is False


def _dy_env(dy):
    script = [{"x": 40 + 2 * i, "y": 176 + dy * i, "scroll": 0, "lives": 2,
               "level0": 0, "level1": 0} for i in range(4)]
    env = FakeEnv(script)
    ctx = _Ctx(env, [0x03AD, 0x03B8, 0x071C, 0x071A, 0x075A, 0x075F, 0x0760],
               step=1, goal_x=-1, target_level=1, start_marker=0, tail_beam=1)
    root = _LevelNode(snap=env.dump_state(), link=None, depth=0, world=40,
                      pmax=40, smax=40, y=176, y_prev=176, fall=0,
                      on_ground=True, lives=2, dy=0)
    return _expand_level(root, 0x00, 2, ctx)


def test_expand_records_real_vertical_dy():
    """回归：节点 y_prev 被更新为当前 y 后，dy 仍保存上一帧真实方向。"""
    up = _dy_env(-4)
    down = _dy_env(+4)
    assert up.y == 172 and up.y_prev == 172   # y_prev 仍是判死用的上一帧
    assert up.dy == -4 and _dy_sign(up) == -1
    assert down.y == 180 and down.y_prev == 180
    assert down.dy == 4 and _dy_sign(down) == 1


def test_dynamic_fingerprint_separates_rise_and_fall():
    def node(dy):
        return _LevelNode(snap=None, link=None, depth=0, world=100, pmax=100,
                          smax=100, y=160, y_prev=160, fall=0,
                          on_ground=False, lives=2, delta=4, dy=dy)
    assert _fp_front_dynamic(node(-4)) != _fp_front_dynamic(node(4))


class _SlowEnv(FakeEnv):
    """每个 step 固定耗时，用于验证宏循环内部真的检查 deadline。"""

    def step(self, bits):
        import time as _time
        _time.sleep(0.0005)
        return super().step(bits)


def test_macro_loop_honors_deadline():
    script = [{"x": 40, "y": 176, "scroll": 0, "lives": 2,
               "level0": 0, "level1": 0} for _ in range(100000)]
    env = _SlowEnv(script)
    t0 = time.monotonic()
    res = search_level(
        env, env.dump_state(), goal_x=-1, target_level=1,
        beam=1, step=1, max_frames=100000, deadline=t0 + 0.05,
        macro_rewind=True, stall_trigger=1,
    )
    elapsed = time.monotonic() - t0
    assert res.level_clear is False
    assert elapsed < 1.0
    assert env.steps < 5000


def test_beam_expansion_honors_deadline():
    script = [{"x": 40, "y": 176, "scroll": 0, "lives": 2,
               "level0": 0, "level1": 0} for _ in range(100000)]
    env = _SlowEnv(script)
    t0 = time.monotonic()
    res = search_level(
        env, env.dump_state(), goal_x=-1, target_level=1,
        beam=1, step=1, max_frames=100000, deadline=t0 + 0.01,
        macro_rewind=False,
    )
    assert res.level_clear is False
    assert time.monotonic() - t0 < 1.0
    assert env.steps < 500


def test_life_gain_is_not_death():
    script = []
    for i in range(30):
        script.append({"x": 40 + 2 * i, "y": 176, "scroll": 0,
                       "lives": 2 if i < 5 else 3,
                       "level0": 0, "level1": 1 if i >= 10 else 0})
    env = FakeEnv(script)
    res = search_level(env, env.dump_state(), goal_x=-1, target_level=1,
                       beam=2, step=1, max_frames=40, macro_rewind=False)
    assert res.level_clear is True


def test_death_mode_lives_ignores_platform_y_wrap():
    """升降平台可把 y 带过 240 再回卷；lives 模式不能按 y 误杀。"""
    res = _run({"clear_at": 30, "floor_at": 2}, goal_x=100, max_frames=200,
               death_mode="lives")
    assert res.level_clear
    res_y = _run({"clear_at": 30, "floor_at": 2}, goal_x=100, max_frames=200)
    assert not res_y.level_clear


def test_search_latches_reward_then_death_before_clear():
    script = []
    for i in range(40):
        lives = 2 if i < 2 else (3 if i < 4 else 2)
        script.append({"x": 40 + 2 * i, "y": 176, "scroll": 0, "lives": lives,
                       "level0": 0, "level1": 1 if i >= 20 else 0})
    env = FakeEnv(script)
    res = search_level(env, env.dump_state(), goal_x=100, target_level=1,
                       beam=4, step=2, max_frames=200, macro_rewind=False)
    assert res.level_clear is False
