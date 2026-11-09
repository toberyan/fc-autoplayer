"""教师轨迹的纯逻辑单测：搜索 → 回放验证 → 可训练轨迹。"""
from __future__ import annotations

from fca.teacher import recover_from_snapshot, replay_recovery
from tests.fake_env import FakeEnv


def _script(n=80, *, clear_at=30, lives_from=None, floor_at=None):
    out = []
    for i in range(n):
        y = 250 if (floor_at is not None and i >= floor_at) else 176
        out.append({
            "x": 40 + 2 * i, "y": y, "scroll": 0, "lives": 2,
            "level0": 0, "level1": 1 if i >= clear_at else 0,
        })
        if lives_from is not None and i >= lives_from:
            out[-1]["lives"] = 1
    return out


def test_recover_returns_verified_trajectory():
    env = FakeEnv(_script())
    roll = recover_from_snapshot(
        env, env.dump_state(), target_level=1, goal_x=100,
        beam=4, step=2, max_frames=200, macro_rewind=False,
    )
    assert roll.ok is True and roll.reason == "clear"
    assert roll.frames <= 32
    ds = roll.dataset()
    assert ds["X"].shape == (roll.frames, 0x0800)
    assert ds["y"].shape == (roll.frames,)
    assert ds["diag"].shape == (roll.frames, 7)
    assert int(ds["y"][0]) in (0x80, 0x81, 0x82, 0x83, 0x00, 0x40, 0x42)
    # 回放后环境必须回到快照点
    assert env.cursor == 0


def test_recover_search_failure_has_no_labels():
    env = FakeEnv(_script(floor_at=8))
    roll = recover_from_snapshot(
        env, env.dump_state(), target_level=1, goal_x=100,
        beam=4, step=2, max_frames=40, macro_rewind=False,
    )
    assert roll.ok is False
    assert roll.reason == "search_failed"
    assert roll.ram is None and roll.actions is None
    assert roll.stuck_x > 0


def test_replay_recovery_detects_death():
    env = FakeEnv(_script(floor_at=10))
    roll = replay_recovery(
        env, env.dump_state(), [[0x80, 20]], target_level=1, goal_x=-1,
    )
    assert roll.ok is False and roll.reason == "rollout_death"
    assert roll.lives_final == 2


def test_replay_recovery_requires_goal_x():
    env = FakeEnv(_script(clear_at=10))
    roll = replay_recovery(
        env, env.dump_state(), [[0x80, 12]], target_level=1, goal_x=10_000,
    )
    assert roll.ok is False and roll.reason == "verify_failed"
    assert "goal_x" in roll.error


def test_stride_keeps_first_frame_and_shrinks_rows():
    env = FakeEnv(_script())
    roll = recover_from_snapshot(
        env, env.dump_state(), target_level=1, goal_x=100,
        beam=4, step=2, max_frames=200, macro_rewind=False, stride=4,
    )
    assert roll.ok is True
    assert roll.ram is not None and roll.actions is not None
    assert roll.ram.shape[0] == roll.actions.shape[0]
    assert roll.ram.shape[0] < roll.frames
    assert roll.ram.shape[0] >= 1


def test_clear_and_life_loss_same_frame_is_failure():
    """清关标记与掉命同帧：必须先判死，不能返回 ok=True。"""
    env = FakeEnv(_script(clear_at=1, lives_from=1))
    roll = replay_recovery(
        env, env.dump_state(), [[0x80, 2]], target_level=1, goal_x=-1,
    )
    assert roll.ok is False
    assert roll.reason == "rollout_death"
    assert roll.lives_final == 1
    assert "life lost" in roll.error


def test_replay_lives_mode_ignores_y_wrap():
    env = FakeEnv(_script(clear_at=10, floor_at=2))
    roll = replay_recovery(
        env, env.dump_state(), [[0x80, 20]], target_level=1, goal_x=-1,
        death_mode="lives",
    )
    assert roll.ok is True and roll.reason == "clear"


def test_replay_latches_reward_then_death():
    script = []
    for i in range(20):
        lives = 2 if i < 2 else (3 if i < 4 else 2)
        script.append({"x": 40 + 2 * i, "y": 176, "scroll": 0, "lives": lives,
                       "level0": 0, "level1": 1 if i >= 10 else 0})
    env = FakeEnv(script)
    roll = replay_recovery(
        env, env.dump_state(), [[0x80, 20]], target_level=1, goal_x=-1,
    )
    assert roll.ok is False and roll.reason == "rollout_death"
    assert roll.lives_start == 2 and roll.lives_final == 2
