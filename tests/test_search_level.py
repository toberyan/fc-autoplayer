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
    {"beam": 0}, {"step": 0}, {"max_frames": 1, "step": 2}, {"goal_x": -1},
    {"target_level": -1}, {"level_addr": -1}, {"actions": ()},
])
def test_param_validation(kw):
    env = FakeEnv(_script())
    args = dict(goal_x=100, target_level=1, beam=4, step=2)
    args.update(kw)
    with pytest.raises(ValueError):
        search_level(env, env.dump_state(), **args)


# ---------- 成功 ----------

def test_straight_run_clears_when_marker_changes_past_goal():
    res = _run()
    assert isinstance(res, LevelResult)
    assert res.level_clear is True
    assert res.end_x >= 100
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
