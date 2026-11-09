"""离线教师：在完整模拟器快照上求解，并把解回放成可训练的逐帧轨迹。

与 ``scripts/augment_policy_data.py`` 的区别：增广脚本把“学生偏离后的状态”直接
配上原路线同一时间的动作，但那个动作不保证能恢复（实测：1-1 第 50 帧注入 1 帧
右键后，原路线后缀在 x=315 撞死）。这里的教师必须先在快照上找到一条**能清关**
的动作序列，再从同一快照逐帧回放、确认没有掉命，才把轨迹交给训练集；教师失败
的状态单独返回原因，不允许伪造标签。

教师只依赖模拟器的 ``load_state/dump_state/step/ram_values``，不依赖内核进程。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from fca.kernel.worker import FALL_Y, _death_reason
from fca.route import level_marker_matches
from fca.search import DEFAULT_ACTIONS, search_level

# 与 collect_local_policy.py / augment_policy_data.py 保持同一诊断列。
DIAG_ADDRS = (0x03AD, 0x03B8, 0x071C, 0x071A, 0x075A, 0x075F, 0x0760)


@dataclass
class RecoveryRollout:
    """教师解 + 回放验证后的逐帧轨迹（失败时 ram/actions/diag 为 None）。"""

    ok: bool
    reason: str                 # clear | search_failed | rollout_death | verify_failed
    segments: list[list[int]] = field(default_factory=list)
    frames: int = 0
    end_x: int = 0
    lives_start: int = -1
    lives_final: int = -1
    ram: np.ndarray | None = None
    actions: np.ndarray | None = None
    prev_action: np.ndarray | None = None
    diag: np.ndarray | None = None
    elapsed_s: float = 0.0
    expanded: int = 0
    layers: int = 0
    stuck_x: int = 0
    last_best_x: list[int] = field(default_factory=list)
    search_elapsed_s: float = 0.0
    error: str = ""

    def dataset(self) -> dict:
        """训练脚本可直接吃的最小字段集合（与 collect_local_policy.py 同构）。"""
        if not self.ok or self.ram is None or self.actions is None:
            raise ValueError(f"教师轨迹不可用（{self.reason}）")
        q = np.zeros(len(self.actions), dtype=np.uint8)
        q[0] = 1                     # 首帧是学生实际访问的查询点
        data = {
            "X": self.ram,
            "y": self.actions.astype(np.uint8),
            "diag": self.diag,
            "query": q,
            "recovery_frames": np.asarray([self.frames], dtype=np.int32),
            "end_x": np.asarray([self.end_x], dtype=np.int32),
        }
        if self.prev_action is not None:
            data["prev_action"] = self.prev_action.astype(np.uint8)
        return data


def _marker_of(a: int, b: int) -> int:
    return ((int(a) & 0xFF) << 4) | (int(b) & 0x0F)


def _read_diag(env, addrs) -> list[int]:
    return [int(v) for v in env.ram_values(addrs)]


def replay_recovery(
    env,
    snap,
    segments: list[list[int]],
    *,
    target_level: int,
    goal_x: int,
    x_addr: int = 0x03AD,
    y_addr: int = 0x03B8,
    scroll_x_addr: int = 0x071C,
    scroll_page_addr: int = 0x071A,
    lives_addr: int = 0x075A,
    level_addr: int = 0x075F,
    stride: int = 1,
    death_mode: str = "y",
    prev_action0: int = 0,
) -> RecoveryRollout:
    """从 ``snap`` 回放 ``segments``，逐帧记录 (RAM, 动作)，直到清关或死亡。

    ``stride > 1`` 时只保留每 stride 帧一个样本，但**仍然逐帧执行**（判死/清关
    不能被跳采样影响）。第一帧（偏离态本身）永远保留，因为它是 DAgger 查询点。
    """
    stride = max(1, int(stride))
    addrs = [x_addr, y_addr, scroll_x_addr, scroll_page_addr, lives_addr,
             level_addr, level_addr + 1]
    t0 = time.perf_counter()
    ram_rows: list[np.ndarray] = []
    act_rows: list[int] = []
    prev_rows: list[int] = []
    diag_rows: list[list[int]] = []
    try:
        env.load_state(snap)
        rv = env.ram_values(addrs)
        start_marker = _marker_of(rv[5], rv[6])
        lives0 = int(rv[4])
        lives = lives0
        lives_prev = lives0
        prev_bits = int(prev_action0) & 0xFF
        x = int(rv[0])
        y = int(rv[1])
        scroll = int(rv[2]) + 256 * int(rv[3])
        world = x + scroll
        max_x = x
        max_world = world
        y_prev: int | None = None
        fall = 0
        frame = 0
        clear = False
        for bits, count in segments:
            bits = int(bits) & 0xFF
            for _ in range(max(0, int(count))):
                keep = frame == 0 or (frame % stride == 0)
                if keep:
                    ram_rows.append(
                        np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
                    )
                    act_rows.append(bits)
                    diag_rows.append(_read_diag(env, addrs))
                _obs, _reward, terminated, truncated, _info = env.step(bits)
                frame += 1
                rv = env.ram_values(addrs)
                x = int(rv[0]); y = int(rv[1])
                scroll = int(rv[2]) + 256 * int(rv[3])
                world = x + scroll
                lives = int(rv[4])
                # 逐帧锁存任何生命下降：奖励生命 2→3 不是死亡，3→2 是。
                if lives < lives_prev:
                    return RecoveryRollout(
                        ok=False, reason="rollout_death", segments=segments,
                        frames=frame, end_x=max_world, lives_start=lives0,
                        lives_final=lives, elapsed_s=time.perf_counter() - t0,
                        error="life lost",
                    )
                lives_prev = lives
                if x > max_x:
                    max_x = x
                if world > max_world:
                    max_world = world
                if level_marker_matches(_marker_of(rv[5], rv[6]), target_level,
                                        start_marker):
                    clear = True
                    break
                if terminated:
                    return RecoveryRollout(
                        ok=False, reason="rollout_death", segments=segments,
                        frames=frame, end_x=max_world, lives_start=lives0,
                        lives_final=lives, elapsed_s=time.perf_counter() - t0,
                        error="terminated",
                    )
                if truncated:
                    return RecoveryRollout(
                        ok=False, reason="verify_failed", segments=segments,
                        frames=frame, end_x=max_world, lives_start=lives0,
                        lives_final=lives, elapsed_s=time.perf_counter() - t0,
                        error="truncated",
                    )
                fall = fall + 1 if y >= FALL_Y else 0
                if death_mode == "lives":
                    reason = ""
                else:
                    reason = _death_reason(
                        x=x, y=y, y_prev=y_prev, world_scroll=scroll,
                        max_x=max_x, lives=lives, initial_lives=lives0,
                        use_lives=True, fall_streak=fall,
                    )
                if reason:
                    return RecoveryRollout(
                        ok=False, reason="rollout_death", segments=segments,
                        frames=frame, end_x=max_world, lives_start=lives0,
                        lives_final=lives, elapsed_s=time.perf_counter() - t0,
                        error=reason,
                    )
                y_prev = y
            if clear:
                break
    finally:
        try:
            env.load_state(snap)
        except Exception:      # noqa: BLE001 - 复原失败不应掩盖主结论
            pass

    elapsed = time.perf_counter() - t0
    if not clear:
        return RecoveryRollout(
            ok=False, reason="verify_failed", segments=segments, frames=frame,
            end_x=max_world, lives_start=lives0, lives_final=lives,
            elapsed_s=elapsed, error="回放结束仍未清关",
        )
    if goal_x >= 0 and max_world < goal_x:
        return RecoveryRollout(
            ok=False, reason="verify_failed", segments=segments, frames=frame,
            end_x=max_world, lives_start=lives0, lives_final=lives,
            elapsed_s=elapsed, error=f"max_world {max_world} < goal_x {goal_x}",
        )
    ram = np.stack(ram_rows) if ram_rows else None
    acts = np.asarray(act_rows, dtype=np.uint8)
    diag = np.asarray(diag_rows, dtype=np.int16)
    prev_action = np.asarray(prev_rows, dtype=np.uint8)
    return RecoveryRollout(
        ok=True, reason="clear", segments=segments, frames=frame,
        end_x=max_world, lives_start=lives0, lives_final=lives,
        ram=ram, actions=acts, prev_action=prev_action, diag=diag,
        elapsed_s=elapsed,
    )


def recover_from_snapshot(
    env,
    snap,
    *,
    target_level: int,
    goal_x: int = -1,
    beam: int = 64,
    step: int = 2,
    max_frames: int = 4000,
    deadline: float | None = None,
    actions=DEFAULT_ACTIONS,
    macro_rewind: bool = True,
    stall_trigger: int = 20,
    rewind: int = 60,
    stride: int = 1,
    x_addr: int = 0x03AD,
    y_addr: int = 0x03B8,
    scroll_x_addr: int = 0x071C,
    scroll_page_addr: int = 0x071A,
    lives_addr: int = 0x075A,
    level_addr: int = 0x075F,
    fingerprint: str = "legacy",
    death_mode: str = "y",
    progress=None,
) -> RecoveryRollout:
    """在快照上搜索并回放验证一条恢复轨迹。

    成功 = 搜索报告清关 **且** 从同一快照回放确实清关、未掉命、达到 ``goal_x``。
    失败保留搜索诊断（stuck_x/last_best_x/reason），调用方据此记录难例。
    """
    t0 = time.perf_counter()
    res = search_level(
        env, snap,
        goal_x=int(goal_x), target_level=int(target_level),
        beam=int(beam), step=int(step), max_frames=int(max_frames),
        deadline=deadline, macro_rewind=bool(macro_rewind),
        stall_trigger=int(stall_trigger), rewind=int(rewind),
        actions=actions, fingerprint=str(fingerprint),
        death_mode=str(death_mode),
        x_addr=int(x_addr), y_addr=int(y_addr),
        scroll_x_addr=int(scroll_x_addr), scroll_page_addr=int(scroll_page_addr),
        lives_addr=int(lives_addr), level_addr=int(level_addr),
        progress=progress,
    )
    search_elapsed = time.perf_counter() - t0
    if not res.level_clear:
        return RecoveryRollout(
            ok=False, reason="search_failed", segments=list(res.segments),
            frames=int(res.total_frames), end_x=int(res.end_x),
            lives_start=int(res.lives_start), lives_final=int(res.lives_final),
            elapsed_s=time.perf_counter() - t0, expanded=int(res.expanded),
            layers=int(res.layers), stuck_x=int(res.stuck_x),
            last_best_x=list(res.last_best_x), search_elapsed_s=search_elapsed,
            error="search did not clear",
        )
    rolled = replay_recovery(
        env, snap, res.segments,
        target_level=int(target_level), goal_x=int(goal_x),
        x_addr=int(x_addr), y_addr=int(y_addr),
        scroll_x_addr=int(scroll_x_addr), scroll_page_addr=int(scroll_page_addr),
        lives_addr=int(lives_addr), level_addr=int(level_addr),
        stride=int(stride), death_mode=str(death_mode),
    )
    rolled.expanded = int(res.expanded)
    rolled.layers = int(res.layers)
    rolled.stuck_x = int(res.stuck_x)
    rolled.last_best_x = list(res.last_best_x)
    rolled.search_elapsed_s = search_elapsed
    rolled.elapsed_s = time.perf_counter() - t0
    return rolled
