"""tas_chain 的对齐原语：状态距离、窗口匹配、区域切换帧过滤。

这些是“TAS 输入逐帧跟踪”的判定核心，错了会静默走错索引（1-2 侧管就是
被当成漂移）。测试不依赖 nes-py：只用构造的教师 npz。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
if str(_REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO / "scripts"))

from tas_chain import Guide, State, Tracker, _marker, _stable  # noqa: E402
from collections import deque
from fca.route import segments_frames


def _guide(tmp_path, rows) -> Guide:
    """rows: [(x, y, scroll_lo, scroll_page, lives, lvl0, lvl1)]"""
    diag = np.asarray(rows, dtype=np.int16)
    n = len(rows)
    path = tmp_path / "teacher.npz"
    # 教师 X 是完整 RAM（对齐检查会读 $0756 形态）；这里只填形态字节。
    X = np.zeros((n, 0x0800), dtype=np.uint8)
    for i, row in enumerate(rows):
        X[i, 0x0756] = row[7]
    np.savez_compressed(
        path,
        X=X,
        y=np.zeros(n, dtype=np.uint8),
        diag=diag,
        frame=np.arange(n, dtype=np.int32),
        marker=np.asarray([_marker(r[5], r[6]) for r in rows], dtype=np.int16),
        wx=np.asarray([r[0] + r[2] + 256 * r[3] for r in rows], dtype=np.int32),
    )
    return Guide(str(path))


def test_state_world_x_is_screen_plus_scroll():
    s = State(120, 176, 256 * 10 + 5, 2, 3, 0)
    assert s.wx == 120 + 2565


def test_dist_rejects_marker_and_lives_mismatch(tmp_path):
    g = _guide(tmp_path, [(40, 176, 0, 0, 2, 0, 2, 0)] * 3)
    ok = State(40, 176, 0, 2, 2, 0)
    assert g.dist(ok, 1) == 0
    assert g.dist(State(40, 176, 0, 3, 2, 0), 1) == 10 ** 6   # 生命不同
    assert g.dist(State(40, 176, 0, 2, 3, 0), 1) == 10 ** 6   # 关卡号不同


def test_best_index_filters_window_and_intro_frames(tmp_path):
    rows = [
        (0, 0, 0, 0, 2, 0, 3, 0),    # 过场帧：x=0，应被 x_min 过滤
        (36, 0, 0, 0, 2, 0, 3, 0),   # 关卡介绍卡
        (40, 176, 0, 0, 2, 0, 3, 0), # 真正的起点
    ]
    g = _guide(tmp_path, rows)
    target = State(40, 176, 0, 2, 3, 0)
    dd, j = g.best_index(target, 0, 3, x_min=1)
    assert (dd, j) == (0, 2)
    # marker 过滤：窗口里没有 marker=4 的帧 → 匹配失败
    dd2, _ = g.best_index(target, 0, 3, marker=4)
    assert dd2 == 10 ** 6


def test_power_mismatch_is_penalised_not_rejected(tmp_path):
    g = _guide(tmp_path, [(40, 176, 0, 0, 2, 0, 2, 2)] * 2)
    small = State(40, 176, 0, 2, 2, 0, 0)
    fire = State(40, 176, 0, 2, 2, 0, 2)
    assert g.dist(fire, 0) == 0
    assert g.dist(small, 0) == 40      # 位置完全一致但形态不同：劣后而不是弃用


def test_stable_requires_identical_xy_and_player_present(tmp_path):
    rows = [
        (0, 0, 0, 0, 2, 0, 3, 0),
        (40, 176, 0, 0, 2, 0, 3, 0),
        (40, 176, 0, 0, 2, 0, 3, 0),
        (40, 176, 0, 0, 2, 0, 3, 0),
        (40, 176, 0, 0, 2, 0, 3, 0),
        (40, 172, 0, 0, 2, 0, 3, 0),
    ]
    g = _guide(tmp_path, rows)
    assert _stable(g, 1)          # 1..4 帧 (x,y) 不变
    assert not _stable(g, 4)      # 第 5 帧 y 变了
    assert not _stable(g, 0)      # x=0 的过场帧不算起点


class CounterEnv:
    def __init__(self, marker_after=None):
        self.t = 0
        self.marker_after = marker_after

    def dump_state(self):
        return self.t

    def load_state(self, snap):
        self.t = snap

    def step(self, bits):
        self.t += 1

    def ram_values(self, addrs):
        values = {0x03AD: self.t, 0x03B8: 176, 0x075A: 2}
        if self.t and self.marker_after is not None:
            values[0x0760] = self.marker_after
        return [values.get(a, 0) for a in addrs]


class MatchingGuide:
    n = 100
    action = [0] * 100

    def best_index(self, state, lo, hi):
        return 0, 10


def test_rewind_truncates_inside_compressed_segment_and_discards_future():
    env = CounterEnv()
    tracker = Tracker(env, MatchingGuide(), verbose=False)
    snaps = deque([(3, 3, 3, 1), (4, 4, 4, 1)])
    segments, frames, index, snap = tracker._rewind([[128, 10]], snaps, 10)
    assert segments == [[128, 3]]
    assert segments_frames(segments) == frames == env.t == 3
    assert all(entry[0] <= frames for entry in snaps)


def test_repair_restores_root_before_caller_executes_result():
    env = CounterEnv()
    tracker = Tracker(env, MatchingGuide(), verbose=False)
    segments, index, state = tracker.repair(0, 0, 0, 2)
    assert segments
    assert env.t == 0
    for bits, count in segments:
        for _ in range(count):
            env.step(bits)
    assert env.t == state.x


def test_progress_search_restores_root_on_success_and_failure():
    for marker, budget in [(1, 1), (None, 0)]:
        env = CounterEnv(marker)
        tracker = Tracker(env, MatchingGuide(), verbose=False)
        env.t = 8  # the supplied snapshot, not the incidental scene, is the root
        segments, state = tracker.search_progress(0, 0, 2, max_seconds=budget)
        assert env.t == 0
        if segments:
            assert marker == 1 and state.marker == 1


def test_unexpected_marker_is_not_clear():
    tracker = Tracker(CounterEnv(9), MatchingGuide(), verbose=False)
    result = tracker.run(0, 0, 10, 2)
    assert result["clear"] is False
    assert result["reason"] == "unexpected_marker"


def test_progress_rejects_unexpected_marker():
    env = CounterEnv(9)
    tracker = Tracker(env, MatchingGuide(), verbose=False)
    segments, _ = tracker.search_progress(0, 0, 2, max_seconds=0.01)
    assert segments is None
    assert env.t == 0
