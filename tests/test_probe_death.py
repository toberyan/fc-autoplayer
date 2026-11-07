"""C1：probe 前缀死亡判定（L1/L2/L3）+ commit 采样 + client commit_frames 校验。

全部用 FakeEnv 驱动，不碰 ROM、不起子进程、不需要 .venv314。
帧下标口径见 tests/fake_env.py：script[i] 就是第 i 帧，dead_frame 也是 0-based。
"""
import pytest

from fca.kernel.client import KernelClient, _probe_payload
from fca.kernel.worker import (
    FALL_STREAK,
    FALL_Y,
    RESPAWN_MAX_X,
    RESPAWN_X,
    WRAP_DROP,
    _death_reason,
    _probe,
)

from fake_env import (
    LIVES_ADDR,
    SCROLL_PAGE_ADDR,
    SCROLL_X_ADDR,
    X_ADDR,
    Y_ADDR,
    FakeEnv,
)

HORIZON = 150
COMMIT = 45


def _frames(n, **kw):
    base = {"x": 40, "y": 176, "scroll": 0, "lives": 3}
    base.update(kw)
    return [dict(base) for _ in range(n)]


def _probe_one(script, *, horizon=HORIZON, commit=COMMIT, env=None):
    env = env or FakeEnv(script)
    snap = env.dump_state()
    out = _probe(env, snap, [[[0x80, horizon]]], horizon, X_ADDR, Y_ADDR,
                 SCROLL_X_ADDR, SCROLL_PAGE_ADDR, LIVES_ADDR, commit_frames=commit)
    return out[0], env, snap


# ---------- L2：掉落 ----------

def test_death_at_frame_40_is_seen():
    # 第 38/39/40 帧 y>=240 连续 3 帧 ⇒ 第 40 帧判死（旧实现要等 $075A，看不见）
    script = _frames(38) + _frames(3, y=245) + _frames(100, y=245)
    r, _env, _snap = _probe_one(script)
    assert r["dead"] is True
    assert r["dead_reason"] == "fell"
    assert r["dead_frame"] == 40
    assert r["frames"] == r["dead_frame"] + 1 == 41
    assert r["frames"] < HORIZON


def test_death_at_frame_120_is_seen():
    script = _frames(118) + _frames(3, y=250) + _frames(20, y=250)
    r, _env, _snap = _probe_one(script)
    assert r["dead"] is True and r["dead_reason"] == "fell"
    assert r["dead_frame"] == 120
    assert r["frames"] == 121


def test_two_offscreen_frames_are_not_death():
    # 只有 2 帧 y>=240，不到 FALL_STREAK，不许判死
    script = _frames(2, y=240)
    r, _env, _snap = _probe_one(script, horizon=2)
    assert r["dead"] is False and r["dead_reason"] == ""
    assert r["dead_frame"] == -1


def test_three_offscreen_frames_are_death():
    script = _frames(3, y=240)
    r, _env, _snap = _probe_one(script, horizon=3)
    assert r["dead"] is True and r["dead_reason"] == "fell"
    assert r["dead_frame"] == FALL_STREAK - 1


def test_y_wrap_is_fell():
    # 实测 255 -> 4 的 uint8 回绕：255-4=251 > WRAP_DROP，必须判 fell
    ys = [176, 176, 250, 255, 4, 10, 12]
    script = [{"x": 40 + i, "y": y, "scroll": 0, "lives": 3} for i, y in enumerate(ys)]
    r, _env, _snap = _probe_one(script, horizon=len(ys))
    assert r["dead"] is True and r["dead_reason"] == "fell"
    assert r["dead_frame"] == 4      # 读 script[4]（y=4）那一帧判死
    assert r["frames"] == 5
    # 判据常量与契约一致
    assert (FALL_Y, FALL_STREAK, WRAP_DROP) == (240, 3, 120)


# ---------- L1：生命值 ----------

def test_lives_change_is_life():
    script = _frames(30) + _frames(60, lives=2)
    r, _env, _snap = _probe_one(script)
    assert r["dead"] is True and r["dead_reason"] == "life"
    assert r["dead_frame"] == 30
    assert r["lives"] == 2 and r["min_lives"] == 2
    assert r["lost_life"] is True     # 语义不变：min_lives < initial_lives


def test_lost_life_is_not_derived_from_dead():
    # 非生命原因的死亡不许把 lost_life 置真
    script = _frames(38) + _frames(3, y=245) + _frames(10, y=245)
    r, _env, _snap = _probe_one(script)
    assert r["dead"] is True and r["dead_reason"] == "fell"
    assert r["lost_life"] is False


# ---------- L3：回到起点 ----------

def test_respawn_is_detected():
    script = ([{"x": 40, "y": 176, "scroll": 0, "lives": 3}]
              + [{"x": 150, "y": 176, "scroll": 0, "lives": 3} for _ in range(10)]
              + [{"x": 8, "y": 176, "scroll": 0, "lives": 3} for _ in range(10)])
    r, _env, _snap = _probe_one(script)
    assert r["dead"] is True and r["dead_reason"] == "respawn"
    assert r["dead_frame"] == 11
    assert (RESPAWN_X, RESPAWN_MAX_X) == (8, 100)


def test_back_to_start_before_crossing_is_not_respawn():
    # 没越过 RESPAWN_MAX_X 就回到左边：只是后退，不算重生
    script = ([{"x": 60, "y": 176, "scroll": 0, "lives": 3} for _ in range(5)]
              + [{"x": 4, "y": 176, "scroll": 0, "lives": 3} for _ in range(5)])
    r, _env, _snap = _probe_one(script)
    assert r["dead"] is False


# ---------- commit 采样 ----------

def test_commit_sampling():
    script = [{"x": 40 + i, "y": 176 - (i % 2), "scroll": 0, "lives": 3}
              for i in range(HORIZON)]
    script[9]["y"] = 176           # 第 9 帧与第 8 帧同 y ⇒ on_ground_commit 真
    r, _env, _snap = _probe_one(script, commit=10)
    assert r["dead"] is False
    assert r["frames"] == HORIZON
    assert r["x_commit"] == 49     # script[9].x = 40 + 9（0-based 第 commit-1 帧）
    assert r["y_commit"] == 176
    assert r["on_ground_commit"] is True
    # 未死候选的 world_x 仍取最后一帧
    assert r["world_x"] == 40 + HORIZON - 1


def test_commit_before_death_keeps_commit_point():
    # 第 10 帧采到 commit，第 40 帧死：x_commit 保持在第 10 帧
    script = [{"x": 40 + i, "y": 176, "scroll": 0, "lives": 3} for i in range(38)]
    script += [{"x": 78, "y": 245, "scroll": 0, "lives": 3} for _ in range(20)]
    r, _env, _snap = _probe_one(script, commit=10)
    assert r["dead"] is True and r["dead_frame"] == 40
    assert r["x_commit"] == 49


def test_death_before_commit_uses_last_good_frame():
    script = [{"x": 40 + i, "y": 176, "scroll": 0, "lives": 3} for i in range(38)]
    script += [{"x": 78, "y": 245, "scroll": 0, "lives": 3} for _ in range(20)]
    r, _env, _snap = _probe_one(script, commit=80)
    assert r["dead"] is True and r["dead_frame"] == 40
    assert r["x_commit"] == 78           # 死亡前最后一帧（script[39]）
    assert r["y_commit"] == 245          # 同上，取最后一帧的 y


def test_commit_frames_clamped_inside_probe():
    # 0 ⇒ 夹到 1；> horizon ⇒ 夹到 horizon（worker 侧不因坏命令失败）
    script = [{"x": 40 + i, "y": 176, "scroll": 0, "lives": 3} for i in range(10)]
    r0, _e, _s = _probe_one(script, horizon=10, commit=0)
    assert r0["x_commit"] == 40
    r1, _e, _s = _probe_one(script, horizon=10, commit=999)
    assert r1["x_commit"] == 49


def test_world_x_includes_scroll():
    script = [{"x": 40, "y": 176, "scroll": 512, "lives": 3} for _ in range(20)]
    r, _env, _snap = _probe_one(script, horizon=20, commit=5)
    assert r["x_commit"] == 40 + 512
    assert r["world_x"] == 40 + 512   # scroll = 0x200 ⇒ 低字节 0，页号 2


# ---------- 提前终止 / 快照复原 ----------

def test_early_death_stops_stepping():
    script = _frames(38) + _frames(3, y=245) + _frames(100, y=245)
    env = FakeEnv(script)
    r, env, _snap = _probe_one(script, env=env)
    assert r["dead"] is True and r["frames"] == 41
    assert env.steps == 41          # 死后再不消耗 horizon 预算


def test_snapshot_restored_after_probe():
    script = _frames(60)
    env = FakeEnv(script)
    snap = env.dump_state()
    out = _probe(env, snap, [[[0x80, 20]], [[0x42, 30]]], 30, X_ADDR, Y_ADDR,
                 SCROLL_X_ADDR, SCROLL_PAGE_ADDR, LIVES_ADDR, commit_frames=10)
    assert len(out) == 2
    assert env.dump_state() == snap
    assert out[1]["candidate"] == 1


def test_empty_candidates_returns_empty():
    env = FakeEnv(_frames(10))
    assert _probe(env, env.dump_state(), [], 10, X_ADDR, Y_ADDR,
                  SCROLL_X_ADDR, SCROLL_PAGE_ADDR, LIVES_ADDR) == []


# ---------- _death_reason 纯函数 ----------

def test_death_reason_priority():
    common = dict(x=40, y=250, y_prev=176, world_scroll=0, max_x=200,
                  lives=2, initial_lives=3, use_lives=True, fall_streak=5)
    assert _death_reason(**common) == "life"          # L1 > L2
    assert _death_reason(**{**common, "lives": 3}) == "fell"
    # 没越过 RESPAWN_MAX_X 就回到左边：只是后退，不算重生
    assert _death_reason(x=8, y=176, y_prev=176, world_scroll=0, max_x=50,
                         lives=3, initial_lives=3, use_lives=True,
                         fall_streak=0) == ""
    # 越过之后回到起点、且滚动量为 0 ⇒ respawn
    assert _death_reason(x=8, y=176, y_prev=176, world_scroll=0, max_x=200,
                         lives=3, initial_lives=3, use_lives=True,
                         fall_streak=0) == "respawn"
    # 滚动量不为 0 时不是“关卡起点”
    assert _death_reason(x=8, y=176, y_prev=176, world_scroll=256, max_x=200,
                         lives=3, initial_lives=3, use_lives=True,
                         fall_streak=0) == ""


# ---------- client 侧 ----------

def test_client_rejects_bad_commit_frames():
    # __new__ 不起子进程/不碰任何属性：校验必须在第一条语句
    obj = KernelClient.__new__(KernelClient)
    for bad in (-1, 151, 1_000):
        with pytest.raises(ValueError):
            obj.probe([], horizon=150, commit_frames=bad)
    with pytest.raises(ValueError):
        obj.probe([], horizon=0, commit_frames=0)


class _StubClient:
    """只实现 probe() 需要的最小属性，验证 0 == horizon 与 payload 透传。"""

    def __init__(self):
        import queue
        import threading
        self._probe_lock = threading.Lock()
        self._probe_id = 0
        self._probes = {}
        self.sent = []
        self.last_probe_frame = -1
        self._queue_mod = queue

    def _send_raw(self, payload):
        self.sent.append(payload)


def test_client_commit_frames_zero_means_horizon():
    stub = _StubClient()
    with pytest.raises(TimeoutError):
        KernelClient.probe(stub, [], horizon=150, commit_frames=0, timeout=0.01)
    assert stub.sent[0]["commit_frames"] == 150
    assert stub.sent[0]["cmd"] == "probe"


def test_probe_payload_shape():
    p = _probe_payload(7, [[[1, 2]]], horizon=30, x_addr=0x03AD, y_addr=0x03B8,
                       scroll_x_addr=0x071C, scroll_page_addr=0x071A,
                       lives_addr=0x075A, commit_frames=12)
    assert p["cmd"] == "probe" and p["id"] == 7 and p["commit_frames"] == 12
    assert p["horizon"] == 30 and p["lives_addr"] == 0x075A
    assert p["candidates"] == [[[1, 2]]]
