#!/usr/bin/env python3
"""用对齐后的 TAS 教师逐帧生成整轮通关 route（TAS 跟踪 + 局部重同步）。

背景（见 docs/status.md「教师对齐」一节）：`smb_world_tas_teacher_aligned.npz`
的 ``y[j]`` 是在 ``j`` 帧生效、把状态从 ``j-1`` 推到 ``j`` 的按键。实测在
nes-py 上用 ``env.step(y[t])`` 可以从同一起点逐帧复现 TAS 的 (x,y,scroll)，
1-1/1-3 位置可以复现；这不证明隐藏动态状态等价。1-4 在 j=7116 位置仍相同，
但我方受击变小。离线搜索只用于构造示范，不是纯视觉正式通关证据。

关卡切换口径（与 fca.route / play_campaign 一致）：
  * ``play_marker``：本关可操作期间的关卡号（$075F/$0760 合成）；
  * ``target_marker``：本关打完、出现下一个关卡号的第一帧（清关证据）；
  * 关卡起点：清关后一直按 0，直到进入下一关且玩家首次出现（x>0）。
    此刻的状态写进 route 的 ``start_marker/start_x/start_y``，prefix 段也在这里结束。

用法（增量推进，一次一关）：

    FCA_GAMES=configs/games_reference.toml PYTHONPATH=src \\
      .venv314/bin/python scripts/tas_chain.py \\
        --chain data/routes/reference_chain.json --level 1-3

同一条命令重复执行会跳过已清关的关卡；``--rerun`` 强制重算。每关写出
``data/routes/reference_<id>.json``，并更新 chain 状态文件。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.config import load_profile                       # noqa: E402
from fca.replay import apply_boot, boot_frames, replay_route  # noqa: E402
from fca.route import (                                   # noqa: E402
    load_route, rom_md5, save_route, segments_frames, trim_segments,
)

X_ADDR = 0x03AD
Y_ADDR = 0x03B8
SCROLL_X_ADDR = 0x071C
SCROLL_PAGE_ADDR = 0x071A
LIVES_ADDR = 0x075A
LEVEL_ADDR = 0x075F
STATE_ADDR = 0x001D
POWER_ADDR = 0x0756

# 每一关的 TAS 区间（frame）与关卡号（按对齐后教师实测的 marker 变化表）。
# play = 本关可操作期间的 marker；target = 打完后的 marker；tas_from = 该关
# TAS 起始帧（教师的 frame 列）。1-1/1-2 已有验证 route，保留在表里用于串接。
LEVELS: list[dict] = [
    {"id": "1-1", "play": 0, "target": 1, "tas_from": 200},
    {"id": "1-2", "play": 2, "target": 3, "tas_from": 2444},
    {"id": "1-3", "play": 3, "target": 4, "tas_from": 4490},
    {"id": "1-4", "play": 4, "target": 16, "tas_from": 6230},
    {"id": "2-1", "play": 16, "target": 17, "tas_from": 7935},
    {"id": "2-2", "play": 18, "target": 19, "tas_from": 10440},
    {"id": "2-3", "play": 19, "target": 20, "tas_from": 13430},
    {"id": "2-4", "play": 20, "target": 32, "tas_from": 15470},
    {"id": "3-1", "play": 32, "target": 33, "tas_from": 17080},
    {"id": "3-2", "play": 33, "target": 34, "tas_from": 19060},
    {"id": "3-3", "play": 34, "target": 35, "tas_from": 21075},
    {"id": "3-4", "play": 35, "target": 48, "tas_from": 22735},
    {"id": "4-1", "play": 48, "target": 49, "tas_from": 24350},
    {"id": "4-2", "play": 50, "target": 51, "tas_from": 27075},
    {"id": "4-3", "play": 51, "target": 52, "tas_from": 29245},
    {"id": "4-4", "play": 52, "target": 64, "tas_from": 30885},
    {"id": "5-1", "play": 64, "target": 65, "tas_from": 32735},
    {"id": "5-2", "play": 65, "target": 66, "tas_from": 34690},
    {"id": "5-3", "play": 66, "target": 67, "tas_from": 36770},
    {"id": "5-4", "play": 67, "target": 80, "tas_from": 38430},
    {"id": "6-1", "play": 80, "target": 81, "tas_from": 40047},
    {"id": "6-2", "play": 81, "target": 82, "tas_from": 42065},
    {"id": "6-3", "play": 82, "target": 83, "tas_from": 44166},
    {"id": "6-4", "play": 83, "target": 96, "tas_from": 45931},
    {"id": "7-1", "play": 96, "target": 97, "tas_from": 47548},
    {"id": "7-2", "play": 98, "target": 99, "tas_from": 49960},
    {"id": "7-3", "play": 99, "target": 100, "tas_from": 52950},
    {"id": "7-4", "play": 100, "target": 112, "tas_from": 54988},
    {"id": "8-1", "play": 112, "target": 113, "tas_from": 57025},
    {"id": "8-2", "play": 113, "target": 114, "tas_from": 60072},
    {"id": "8-3", "play": 114, "target": 115, "tas_from": 62210},
    {"id": "8-4", "play": 115, "target": 128, "tas_from": 64316},
]
LEVEL_BY_ID = {lv["id"]: lv for lv in LEVELS}

# 重同步/清关搜索用的动作集：方向 + A/B 的常用组合（SMB 的 8 bit 掩码）。
REPAIR_ACTIONS = (0x00, 0x01, 0x02, 0x03, 0x80, 0x81, 0x82, 0x83,
                  0x40, 0x41, 0x42, 0x43)
REPAIR_DURATIONS = (1, 2, 4, 8)


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _marker(l0: int, l1: int) -> int:
    return ((int(l0) & 0xFF) << 4) | (int(l1) & 0x0F)


class State:
    __slots__ = ("x", "y", "scroll", "wx", "lives", "marker", "grounded", "power")

    def __init__(self, x, y, scroll, lives, marker, grounded, power=-1):
        self.x, self.y, self.scroll = int(x), int(y), int(scroll)
        self.wx = self.x + self.scroll
        self.lives, self.marker, self.grounded = int(lives), int(marker), int(grounded)
        self.power = int(power)

    def __repr__(self) -> str:  # 日志用
        return (f"x={self.x} y={self.y} wx={self.wx} lives={self.lives} "
                f"m={self.marker} g={self.grounded} p={self.power}")


def read_state(env) -> State:
    rv = [int(v) for v in env.ram_values(
        [X_ADDR, Y_ADDR, SCROLL_X_ADDR, SCROLL_PAGE_ADDR, LIVES_ADDR,
         LEVEL_ADDR, LEVEL_ADDR + 1, STATE_ADDR, POWER_ADDR])]
    return State(rv[0], rv[1], rv[2] + 256 * rv[3], rv[4],
                 _marker(rv[5], rv[6]), rv[7], rv[8])


class Guide:
    """对齐后的 TAS 状态表：按帧号取 (x, y, wx, lives, marker, grounded)。"""

    def __init__(self, path: str) -> None:
        d = np.load(path, allow_pickle=False)
        self.action = np.asarray(d["y"], dtype=np.uint8)
        diag = np.asarray(d["diag"], dtype=np.int32)
        self.frame = np.asarray(d["frame"], dtype=np.int32)
        self.wx = np.asarray(d["wx"], dtype=np.int32)
        self.marker = np.asarray(d["marker"], dtype=np.int32)
        self.x = diag[:, 0]
        self.y = diag[:, 1]
        self.lives = diag[:, 4]
        # 教师 X 是完整 2048 字节 RAM：把 $0756（形态：0 小 / 1 大 / 2 火）
        # 也纳入对齐。形态不同意味着碰撞体/受击结果不同，位置再准也不等价。
        self.power = np.asarray(d["X"][:, 0x0756], dtype=np.int32)
        # 注意：教师 diag 只有 [$03AD,$03B8,$071C,$071A,$075A,$075F,$0760]，
        # 没有 $001D（接地）。早期版本把 diag[:,6]($0760 关卡号) 当成 grounded，
        # 会让“稳定起点”判定恒失败；这里不再暴露该字段。
        self.n = int(self.frame.shape[0])

    def dist(self, s: State, j: int, *, y_weight: int = 1) -> int:
        """状态距离；掉命/关卡号不同直接视为不可对齐。"""
        if j < 0 or j >= self.n:
            return 10 ** 6
        if s.marker != int(self.marker[j]) or s.lives != int(self.lives[j]):
            return 10 ** 6
        # 形态只按“小/大”分类惩罚：大(power=1) 与火(power=2) 的碰撞体相同，
        # 只差能不能发射火球。实测 1-4 里跟踪到火力花时会短暂变成 2，
        # 若把 1 与 2 当成不同状态会误判成漂移并放弃整条 TAS 尾段。
        pen = 0
        if hasattr(s, "power") and s.power >= 0 and self.power[j] >= 0:
            if (s.power == 0) != (int(self.power[j]) == 0):
                pen = 40
        return (abs(s.x - int(self.x[j])) + y_weight * abs(s.y - int(self.y[j]))
                + abs(s.wx - int(self.wx[j])) + pen)

    def best_index(self, s: State, lo: int, hi: int,
                   *, x_min: int = 0, marker: int = -1) -> tuple[int, int]:
        """窗口内最接近的 TAS 下标；``x_min``/``marker`` 用来跳过关场帧。"""
        lo = max(0, int(lo))
        hi = min(self.n, int(hi))
        best = (10 ** 6, -1)
        for j in range(lo, hi):
            if x_min and int(self.x[j]) < int(x_min):
                continue
            if marker >= 0 and int(self.marker[j]) != int(marker):
                continue
            dd = self.dist(s, j)
            if dd < best[0]:
                best = (dd, j)
                if dd == 0:
                    break
        return best

    def first_frame(self, marker: int, lo: int, hi: int,
                    *, need_x: bool = False) -> int:
        for j in range(max(0, lo), min(self.n, hi)):
            if int(self.marker[j]) != int(marker):
                continue
            if need_x and int(self.x[j]) <= 0:
                continue
            return j
        return -1


def _replay_segments(env, segments) -> None:
    for bits, count in segments:
        for _ in range(int(count)):
            env.step(int(bits) & 0xFF)


class Tracker:
    """逐帧跟踪 TAS，并在漂移/掉命时做局部重同步搜索。"""

    def __init__(self, env, guide: Guide, *, tol: int = 8, repair_beam: int = 32,
                 repair_horizon: int = 24, repair_window: int = 10,
                 verbose: bool = True, trace: int = 0,
                 search_seconds: float = 300.0) -> None:
        self.env = env
        self.guide = guide
        self.tol = int(tol)
        self.repair_beam = int(repair_beam)
        self.repair_horizon = int(repair_horizon)
        self.repair_window = int(repair_window)
        self.verbose = verbose
        self.trace = int(trace)
        self.search_seconds = float(search_seconds)
        self._traced = 0

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def repair(self, snap, i: int, play_marker: int, lives_min: int):
        """离线探测事务：无论结果如何，恢复根快照，由调用方执行返回动作一次。"""
        try:
            self.env.load_state(snap)
            return self._repair(snap, i, play_marker, lives_min)
        finally:
            self.env.load_state(snap)

    def _repair(self, snap, i: int, play_marker: int, lives_min: int):
        """从快照出发找一段 macro，把状态拉回 TAS 轨迹（任意 j∈[i-h, i+h+w]）。

        返回 ``(segments, j, state)``；找不到返回 ``(None, -1, state)``。
        """
        env, g = self.env, self.guide
        jlo = max(i - self.repair_window, 0)
        jhi = min(i + self.repair_horizon + self.repair_window, g.n)
        beam = [(0, i, snap, [], None)]
        best = (10 ** 6, i, snap, [], None)
        for _ in range(6):
            children = []
            for _cost0, j0, node_snap, segs, _state in beam:
                for bits in REPAIR_ACTIONS:
                    for dur in REPAIR_DURATIONS:
                        env.load_state(node_snap)
                        alive = True
                        state = None
                        for _k in range(int(dur)):
                            env.step(int(bits))
                            state = read_state(env)
                            if state.lives < lives_min:
                                alive = False
                                break
                            if state.marker != play_marker:
                                alive = False
                                break
                        if not alive or state is None:
                            continue
                        j_lo = max(j0 + dur - self.repair_window, jlo)
                        j_hi = min(j0 + dur + self.repair_window, jhi)
                        dd, j = g.best_index(state, j_lo, j_hi)
                        # 必须比起点更靠前：否则“修回上一帧”会被当成成功，
                        # 下一帧又漂移，形成无限修复循环。
                        if j <= int(i) + 1:
                            continue
                        children.append((dd, j, env.dump_state(),
                                         segs + [[int(bits), int(dur)]], state))
                        if dd < best[0]:
                            best = children[-1]
            if not children:
                break
            children.sort(key=lambda c: (c[0], -c[1]))
            if children[0][0] <= self.tol:
                dd, j, node_snap, segs, state = children[0]
                self._log(f"  repair ok: {len(segs)} macros -> j={j} d={dd}")
                return segs, j, state
            beam = children[: self.repair_beam]
        dd, j, _snap, segs, state = best
        if segs and dd <= self.tol * 3:
            self._log(f"  repair partial: {len(segs)} macros -> j={j} d={dd}")
            return segs, j, state
        self._log(f"  repair failed (best d={dd} j={j})")
        return None, -1, state

    def search_progress(self, snap, play_marker: int, lives_min: int,
                        *, max_seconds: float = 300.0, beam_size: int = 120):
        """从指定根快照探测，退出时恢复根；不把最后一个候选留给调用方。"""
        try:
            self.env.load_state(snap)
            return self._search_progress(snap, play_marker, lives_min,
                                         max_seconds=max_seconds, beam_size=beam_size)
        finally:
            self.env.load_state(snap)

    def _search_progress(self, snap, play_marker: int, lives_min: int,
                         *, max_seconds: float, beam_size: int):
        """纯进度 beam：只要求活着并尽量往右走，目标是关卡号变化。

        用于 TAS 尾段物理漂移无法逐帧复现的场合（1-4 的 Bowser 桥）。保留策略
        按 ``y`` 分组——升降台/移动桥的关键是“在不同的高度上都留一个活着的最优
        状态”，否则等着平台的分支会被“贴着障碍刷最远 x”的分支挤掉。
        """
        env = self.env
        acts = (0x00, 0x01, 0x02, 0x80, 0x82, 0x83, 0x81, 0x40, 0x42)
        durs = (4, 8, 16, 32, 64)

        root_state = read_state(env)
        beam = [(root_state.wx, root_state.y, snap, [], root_state)]
        best = (root_state.wx, root_state, [])
        t0 = time.monotonic()
        while beam and time.monotonic() - t0 < float(max_seconds):
            children: dict = {}
            for _w0, _y0, node_snap, segs, _st in beam:
                for bits in acts:
                    for dur in durs:
                        if time.monotonic() - t0 >= max_seconds:
                            return None, best[1]
                        env.load_state(node_snap)
                        alive = True
                        st = None
                        used = 0
                        for _k in range(int(dur)):
                            env.step(int(bits))
                            used += 1
                            st = read_state(env)
                            if st.lives < lives_min:
                                alive = False
                                break
                            if st.marker != int(play_marker):
                                if st.marker != self._target(play_marker):
                                    alive = False
                                    break
                                out = segs + [[int(bits), int(used)]]
                                self._log(f"  progress search: clear with "
                                          f"{len(out)} macros")
                                return out, st
                        if not alive or st is None:
                            continue
                        key = (st.wx // 8, st.y // 8, st.power, st.grounded)
                        score = st.wx + 400 * max(0, st.power)
                        child = (score, st.y, env.dump_state(),
                                 segs + [[int(bits), int(dur)]], st)
                        old = children.get(key)
                        if old is None or (child[0], -child[1]) > (old[0], -old[1]):
                            children[key] = child
                        if (child[0], -child[1]) > (best[0], -best[1].y):
                            best = (child[0], st, segs + [[int(bits), int(dur)]])
            if not children:
                break
            # 每个 y 桶留最优（高度多样性），再按 x 补齐
            by_y: dict = {}
            for child in children.values():
                bucket = child[4].y // 8
                old = by_y.get(bucket)
                if old is None or child[0] > old[0]:
                    by_y[bucket] = child
            keep = list(by_y.values())
            if len(keep) < int(beam_size):
                rest = sorted((c for c in children.values() if c not in keep),
                              key=lambda c: (-c[0], c[1]))
                keep.extend(rest[: int(beam_size) - len(keep)])
            keep.sort(key=lambda c: (-c[0], c[1]))
            beam = keep[: int(beam_size)]
            self._log(f"  progress search: beam={len(beam)} best_score={best[0]} "
                      f"states={len(children)} {time.monotonic() - t0:.1f}s")
        return None, best[1]

    def _rewind(self, segments, snaps, frames):
        """回退 20 帧：返回 (segments, frames, i)。"""
        f0, j0, snap, seg_len = snaps[max(0, len(snaps) - 20)]
        segments = trim_segments(segments, f0)
        while snaps and snaps[-1][0] > f0:
            snaps.pop()
        self.env.load_state(snap)
        return segments, f0, j0, snap

    @staticmethod
    def _target(play_marker):
        return next(lv["target"] for lv in LEVELS if lv["play"] == play_marker)

    def run(self, i: int, play_marker: int, max_frames: int, lives_min: int):
        """从 TAS 下标 i 开始跟踪到关卡号变化。

        返回 dict(segments, clear, frames, end_x, lives, repairs, rewinds, j, state)。
        """
        env, g = self.env, self.guide
        segments: list[list[int]] = []
        frames = 0
        repairs = 0
        rewinds = 0
        hard_fails = 0
        snaps: deque = deque(maxlen=40)      # (frames, tas_index, snapshot, len(segments))
        failure = {"clear": False, "repairs": repairs, "rewinds": rewinds}

        def result(clear, state, j, reason=""):
            out = {"segments": segments, "clear": clear, "frames": frames,
                   "end_x": state.wx, "lives": state.lives, "repairs": repairs,
                   "rewinds": rewinds, "j": j, "state": state, "reason": reason,
                   "clear_marker": state.marker}
            return out

        while frames < int(max_frames):
            if repairs + rewinds >= 40:
                return result(False, read_state(env), i, "too_many_repairs")
            snaps.append((frames, i, env.dump_state(), len(segments)))
            j = i + 1
            if j >= g.n:
                return result(False, read_state(env), i, "teacher_end")
            bits = int(g.action[j])
            env.step(bits)
            frames += 1
            if segments and segments[-1][0] == bits:
                segments[-1][1] += 1
            else:
                segments.append([bits, 1])
            state = read_state(env)
            if state.marker != int(play_marker):
                clear = state.marker == self._target(play_marker) and state.lives >= lives_min
                return result(clear, state, j, "clear" if clear else "unexpected_marker")
            if state.lives < int(lives_min):
                rewinds += 1
                self._log(f"  DIED at j={j} wx={state.wx}; rewind")
                snaps.pop()                       # 死亡帧本身不参与回退
                if not snaps:
                    return result(False, state, j, "died_no_snapshot")
                segments, frames, i, snap = self._rewind(segments, snaps, frames)
                segs, jj, st = self.repair(snap, i, play_marker, lives_min)
                if segs is None:
                    return result(False, st or state, i, "repair_failed")
                for b, n in segs:
                    for _ in range(int(n)):
                        env.step(int(b))
                    if segments and segments[-1][0] == b:
                        segments[-1][1] += int(n)
                    else:
                        segments.append([int(b), int(n)])
                    frames += int(n)
                i = jj
                repairs += 1
                continue
            # 区域切换帧：两侧都会出现 (0,0) 并伴随 scroll 归零/跳变，
            # 此时按 TAS 继续输入即可（实测 1-2 的侧管中转只差 6~10 帧），
            # 不能当成漂移去做重同步。
            if (state.x == 0 and state.y == 0) or (
                    int(g.x[j]) == 0 and int(g.y[j]) == 0):
                i = j
                continue
            dd = g.dist(state, j)
            if dd <= self.tol:
                if dd > 2 and self.trace and self._traced < self.trace:
                    self._traced += 1
                    print(f"  trace t={j} dd={dd} ours=({state.x},{state.y},"
                          f"{state.wx}) tas=({int(g.x[j])},{int(g.y[j])},"
                          f"{int(g.wx[j])})", flush=True)
                i = j
                continue
            # 小漂移先尝试在 TAS 里前后找一个更近的帧（1 帧滞后很常见）
            dd2, j2 = g.best_index(state, j, min(j + 12, g.n))
            if dd2 <= self.tol:
                if dd2 > 2:
                    self._log(f"  realign j={j}->{j2} d={dd2} at wx={state.wx}")
                i = j2
                continue
            if len(snaps) >= 2:
                self._log(f"  drift at j={j} d={dd} wx={state.wx}; repair")
                segments, frames, i, snap = self._rewind(segments, snaps, frames)
                segs, jj, st = self.repair(snap, i, play_marker, lives_min)
                if segs is not None and jj > i + 8:
                    for b, n in segs:
                        for _ in range(int(n)):
                            env.step(int(b))
                        if segments and segments[-1][0] == b:
                            segments[-1][1] += int(n)
                        else:
                            segments.append([int(b), int(n)])
                        frames += int(n)
                    i = jj
                    repairs += 1
                    hard_fails = 0
                    continue
                # 精确跟踪到头：改用 TAS 软目标做清关搜索
                hard_fails += 1
                if hard_fails >= 1:
                    self._log("  switch to progress search")
                    segs, st = self.search_progress(
                        snap, play_marker, lives_min,
                        max_seconds=self.search_seconds)
                    if segs is None:
                        return result(False, st, i, "progress_search_failed")
                    for b, n in segs:
                        for _ in range(int(n)):
                            env.step(int(b))
                        if segments and segments[-1][0] == b:
                            segments[-1][1] += int(n)
                        else:
                            segments.append([int(b), int(n)])
                        frames += int(n)
                    st = read_state(env)
                    if st.marker == self._target(play_marker) and st.lives >= lives_min:
                        return result(True, st, i, "progress_search_clear")
                    return result(False, st, i, "progress_search_incomplete")
                return result(False, read_state(env), i, "drift_unrepairable")
            i = j
            if repairs > 40:
                return result(False, read_state(env), i, "too_many_repairs")
        return result(False, read_state(env), i, "max_frames")


def _stable(guide: Guide, j: int, span: int = 3) -> bool:
    """TAS 里 ``j`` 起连续 span 帧 (x,y) 不变——给实时 campaign 留出稳定切换点。"""
    if int(guide.x[j]) <= 0 or j + span >= guide.n:
        return False
    for k in range(1, span + 1):
        if (int(guide.x[j + k]) != int(guide.x[j])
                or int(guide.y[j + k]) != int(guide.y[j])):
            return False
    return True


def _wait_for_start(env, guide: Guide, tas_from: int, *, tol: int,
                    max_wait: int, lives_min: int, marker: int = -1):
    """按 0 等到与 TAS 起点对齐（优先稳定接地帧）。

    返回 ``(wait_segments, state, j)``。``j`` 是与当前状态最接近的 TAS 下标；
    若始终对齐不上，返回窗口内最近的下标并让调用方决定是否继续。
    """
    lo, hi = tas_from - 40, tas_from + 400
    segments: list[list[int]] = []
    state = read_state(env)
    best = (10 ** 6, tas_from)
    snap_first = None
    frames_first = 0
    j_first = -1
    for _ in range(int(max_wait)):
        if state.lives < int(lives_min):
            return segments, state, best[1]
        dd, j = guide.best_index(state, lo, hi, x_min=1, marker=marker)
        if dd < best[0]:
            best = (dd, j)
        if dd <= tol:
            # 优先“连续 3 帧 (x,y) 不变”的稳定起点：实时 campaign 的等待循环
            # 可能跳帧，介绍卡只有 1~2 帧的瞬时状态容易错过。找不到稳定帧时
            # 最多多等 40 帧，然后回到第一次精确匹配的现场。
            if _stable(guide, j):
                return segments, state, j
            if snap_first is None:
                snap_first = env.dump_state()
                frames_first = segments_frames(segments)
                j_first = j
            elif segments_frames(segments) - frames_first >= 40:
                env.load_state(snap_first)
                segments = trim_segments(segments, frames_first)
                return segments, read_state(env), j_first
        env.step(0)
        if segments and segments[-1][0] == 0:
            segments[-1][1] += 1
        else:
            segments.append([0, 1])
        state = read_state(env)
    return segments, state, best[1]


def _parse(argv):
    ap = argparse.ArgumentParser(prog="tas_chain.py")
    ap.add_argument("--game", default="supermario_reference")
    ap.add_argument("--teacher",
                    default="data/local_policy/smb_world_tas_teacher_aligned.npz")
    ap.add_argument("--chain", default="data/routes/reference_chain.json")
    ap.add_argument("--routes-dir", default="data/routes")
    ap.add_argument("--level", default=None, help="只处理到这一关（含）")
    ap.add_argument("--all", action="store_true", help="一路推进到表尾")
    ap.add_argument("--rerun", action="store_true", help="重算 --level 指定的关卡")
    ap.add_argument("--tol", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=4000)
    ap.add_argument("--max-wait", type=int, default=2400)
    ap.add_argument("--repair-beam", type=int, default=32)
    ap.add_argument("--repair-horizon", type=int, default=24)
    ap.add_argument("--search-seconds", type=float, default=300.0,
                    help="退路进度搜索的预算（秒）")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--trace", type=int, default=0,
                    help="打印前 N 个 dd>2 的帧（排查逐帧漂移）")
    return ap.parse_args(argv)


def _load_chain(path: Path, game: str) -> dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"game": game, "levels": {}, "created_at": _now()}


def _prefix_of(chain: dict, upto: int) -> list[list[int]]:
    """前 ``upto`` 关的 (wait + segments) 串联。"""
    out: list[list[int]] = []
    for lv in LEVELS[:upto]:
        info = chain["levels"][lv["id"]]
        out.extend([[int(b), int(n)] for b, n in info["wait_segments"]])
        out.extend([[int(b), int(n)] for b, n in info["segments"]])
    return out


def main(argv=None) -> int:
    args = _parse(argv)
    profile = load_profile(args.game)
    rom = os.path.expanduser(profile.rom)
    md5 = rom_md5(rom)
    boot = list(profile.boot)
    bframes = boot_frames(boot)
    chain_path = Path(args.chain)
    chain = _load_chain(chain_path, args.game)
    if chain.get("game") != args.game:
        print(f"chain: game {chain.get('game')} != {args.game}", file=sys.stderr)
        return 2
    guide = Guide(args.teacher)
    ids = [lv["id"] for lv in LEVELS]
    limit = len(LEVELS)
    if args.level:
        if args.level not in ids:
            print(f"chain: 未知关卡 {args.level}", file=sys.stderr)
            return 2
        limit = ids.index(args.level) + 1

    first = limit
    for k in range(limit):
        lv = LEVELS[k]
        if args.rerun and lv["id"] == args.level:
            first = k
            break
        if not chain["levels"].get(lv["id"], {}).get("clear"):
            first = k
            break
    if first >= limit:
        print("chain: 目标区间已全部清关", flush=True)
        return 0

    from nes_py.nes_env import NESEnv
    env = NESEnv(rom, render_mode="rgb_array")
    try:
        env.reset()
        apply_boot(env, boot)
        for lv in LEVELS[:first]:
            info = chain["levels"][lv["id"]]
            _replay_segments(env, info["wait_segments"])
            _replay_segments(env, info["segments"])
        state = read_state(env)
        lives0 = state.lives
        print(f"chain: start {state} boot={bframes} first={LEVELS[first]['id']}",
              flush=True)
        for k in range(first, limit):
            lv = LEVELS[k]
            play_marker, target = int(lv["play"]), int(lv["target"])
            tas_from = int(lv["tas_from"])
            wait_segs, state, j0 = _wait_for_start(
                env, guide, tas_from, tol=args.tol,
                max_wait=args.max_wait, lives_min=lives0,
                marker=play_marker)
            dd = guide.dist(state, j0)
            print(f"chain: {lv['id']} start j={j0} d={dd} {state} "
                  f"wait={segments_frames(wait_segs)}", flush=True)
            if state.marker != play_marker or state.lives < lives0:
                print(f"chain: {lv['id']} 未能进入关卡 {state}", file=sys.stderr)
                return 1
            if dd > args.tol:
                print(f"chain: {lv['id']} 起点距 TAS d={dd}（继续，靠跟踪纠偏）",
                      file=sys.stderr)
            start = state
            tracker = Tracker(env, guide, tol=args.tol,
                              repair_beam=args.repair_beam,
                              repair_horizon=args.repair_horizon,
                              verbose=not args.quiet, trace=args.trace,
                              search_seconds=args.search_seconds)
            t0 = time.monotonic()
            res = tracker.run(j0, play_marker, args.max_frames, lives0)
            elapsed = time.monotonic() - t0
            print(f"chain: {lv['id']} frames={res['frames']} clear={res['clear']} "
                  f"repairs={res['repairs']} rewinds={res['rewinds']} "
                  f"end_wx={res['end_x']} lives={res['lives']} "
                  f"{res['reason']} {elapsed:.1f}s", flush=True)
            if not res["clear"]:
                partial = (Path(args.routes_dir) /
                           f"reference_{lv['id']}_partial.json")
                partial.write_text(json.dumps({
                    "level": lv["id"], "frames": res["frames"],
                    "segments": res["segments"], "end_x": res["end_x"],
                    "lives": res["lives"], "repairs": res["repairs"],
                    "rewinds": res["rewinds"], "reason": res["reason"],
                    "tas_index": res["j"], "state": repr(res["state"]),
                }, ensure_ascii=False) + "\n", encoding="utf-8")
                print(f"chain: 未清关，段写到 {partial}", file=sys.stderr)
                return 1

            end_lives = res["lives"]
            clear_marker = int(res.get("clear_marker", target))
            if clear_marker != target:
                print(f"chain: 拒绝意外 marker={clear_marker}，预期 {target}", file=sys.stderr)
                return 1
            segments = [[int(b), int(n)] for b, n in res["segments"]]
            prefix = _prefix_of(chain, k) + [[int(b), int(n)] for b, n in wait_segs]
            route = {
                "game": args.game,
                "level": lv["id"],
                "rom_md5": md5,
                "boot_frames": bframes,
                "segments": segments,
                "total_frames": segments_frames(segments),
                "end_x": int(res["end_x"]),
                "level_clear": True,
                "lives_start": int(lives0),
                "lives_final": int(end_lives),
                "created_at": _now(),
                "prefix_segments": prefix,
                "prefix_frames": segments_frames(prefix),
                "start_marker": int(start.marker),
                "start_x": int(start.x),
                "start_y": int(start.y),
            }
            out = Path(args.routes_dir) / f"reference_{lv['id']}.json"
            candidate = out.with_name(out.stem + "_candidate.json")
            save_route(candidate, route)
            print(f"chain: wrote {out} total={route['total_frames']} "
                  f"prefix={route['prefix_frames']}", flush=True)
            if not args.no_verify:
                ver_env = NESEnv(rom, render_mode="rgb_array")
                try:
                    rep = replay_route(ver_env, load_route(candidate), boot,
                                       target_level=int(target))
                finally:
                    ver_env.close()
                print(f"chain: verify {rep.line()}", flush=True)
                if not (rep.level_clear and not rep.life_lost):
                    print("chain: 独立回放未通过", file=sys.stderr)
                    return 1
            else:
                print(f"chain: 未验收候选保留在 {candidate}，不晋级 chain", file=sys.stderr)
                return 1
            save_route(out, route)
            chain["levels"][lv["id"]] = {
                "play_marker": play_marker,
                "target_marker": target,
                "tas_from": int(j0),
                "start_marker": int(start.marker),
                "start_x": int(start.x),
                "start_y": int(start.y),
                "segments": segments,
                "wait_segments": [[int(b), int(n)] for b, n in wait_segs],
                "frames": int(res["frames"]),
                "repairs": int(res["repairs"]),
                "rewinds": int(res["rewinds"]),
                "clear": True,
            }
            # 本关的 wait 属于下一关的 prefix：并入上一关记录的 wait 链
            chain["levels"][lv["id"]]["wait_frames"] = segments_frames(wait_segs)
            chain["boot_frames"] = bframes
            chain["rom_md5"] = md5
            chain["updated_at"] = _now()
            chain_path.parent.mkdir(parents=True, exist_ok=True)
            chain_path.write_text(
                json.dumps(chain, ensure_ascii=False, indent=1) + "\n",
                encoding="utf-8")
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
