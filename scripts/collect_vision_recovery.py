#!/usr/bin/env python3
"""视觉策略 DAgger 数据：学生跑到卡住/掉命，教师从完整快照求解，回放成画面轨迹。

    PYTHONPATH=src .venv314/bin/python scripts/collect_vision_recovery.py \\
        --model models/fc_smb_vision_policy.npz \\
        --out data/local_policy/smb_1-1_vision_recovery.npz

学生只看画面；教师在 RAM 快照上搜索并回放验证。输出 F/y/diag/query，
可直接与 ``smb_1-1_vision.npz`` 合并训练。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.config import load_profile                    # noqa: E402
from fca.decide.local_model import LocalPolicy         # noqa: E402
from fca.live import life_dropped                       # noqa: E402
from fca.route import load_level_entry                 # noqa: E402
from fca.search import DEFAULT_ACTIONS                  # noqa: E402
from fca.vision import (                                 # noqa: E402
    PREPROCESS_VERSION, build_feature, to_gray,
)
from fca.teacher import DIAG_ADDRS, recover_from_snapshot  # noqa: E402

DIAG = list(DIAG_ADDRS)


def _parse(argv):
    ap = argparse.ArgumentParser(prog="collect_vision_recovery.py")
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--level", default="1-1")
    ap.add_argument("--model", default="models/fc_smb_vision_policy.npz")
    ap.add_argument("--out", default="data/local_policy/smb_1-1_vision_recovery.npz")
    ap.add_argument("--max-frames", type=int, default=3000)
    ap.add_argument("--stall-frames", type=int, default=60)
    ap.add_argument("--beam", type=int, default=64)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--max-seconds", type=float, default=600.0)
    ap.add_argument("--backoff", type=int, default=30,
                    help="从失败点回退的帧数；查询更早的可恢复状态")
    ap.add_argument("--rom", default=None)
    return ap.parse_args(argv)


def _boot_obs(env, boot):
    obs = None
    for step in boot:
        for _ in range(int(getattr(step, "wait", 0))):
            obs, *_ = env.step(0)
        for _ in range(int(getattr(step, "frames", 0))):
            obs, *_ = env.step(int(getattr(step, "bits", 0)) & 0xFF)
    return obs


def main(argv=None) -> int:
    args = _parse(argv)
    try:
        profile = load_profile(args.game)
        spec = load_level_entry(args.game, args.level)
        policy = LocalPolicy(args.model)
    except Exception as exc:  # noqa: BLE001
        print(f"vision-recovery: {exc}", file=sys.stderr)
        return 2
    rom = os.path.expanduser(args.rom or profile.rom)
    if not Path(rom).is_file():
        print(f"vision-recovery: ROM 不存在：{rom}", file=sys.stderr)
        return 2
    try:
        from nes_py.nes_env import NESEnv
    except ImportError as exc:
        print(f"vision-recovery: 需要 nes-py（.venv314）：{exc}", file=sys.stderr)
        return 2

    stack = int(policy.stack)
    frame_hw = tuple(policy.frame_hw) if policy.frame_hw else (60, 64)
    env = NESEnv(rom, render_mode="rgb_array")
    try:
        env.reset()
        obs = _boot_obs(env, profile.boot)
        buf: deque = deque(maxlen=stack)
        action_hist: deque = deque(maxlen=stack)
        last_x = -1
        prev_lives = 2
        stall = 0
        failure = "max_frames"
        history: deque = deque(maxlen=max(1, int(args.backoff)) + 1)
        for _ in range(max(1, int(args.max_frames))):
            g = to_gray(obs, frame_hw)
            buf.append(g)
            while len(buf) < stack:
                buf.appendleft(g)
            last_action = int(action_hist[-1]) if action_hist else 0
            feat = build_feature(list(buf), last_action, policy.classes, stack,
                                 with_action=policy.uses_action_history)
            act = policy.predict(feat)
            action_hist.append(int(act))
            obs, *_ = env.step(act)
            rv = [int(v) for v in env.ram_values(DIAG)]
            marker = ((rv[5] & 0xFF) << 4) | (rv[6] & 0x0F)
            if marker == 1:
                print("vision-recovery: student cleared, no recovery needed")
                return 0
            lives = int(rv[4])
            x = rv[0] + rv[2] + 256 * rv[3]
            g_after = to_gray(obs, frame_hw)
            st_frames = (list(buf) + [g_after])[-stack:]
            while len(st_frames) < stack:
                st_frames.insert(0, st_frames[0])
            st_actions = list(action_hist)[-stack:]
            while len(st_actions) < stack:
                st_actions.insert(0, 0)
            history.append({
                "snap": env.dump_state(), "screen": obs,
                "pre_frames": st_frames, "pre_actions": st_actions,
                "x": x, "lives": lives,
            })
            if life_dropped(prev_lives, lives):
                failure = "life_lost"
                break
            prev_lives = lives
            if x <= last_x:
                stall += 1
            else:
                stall = 0
                last_x = x
            if stall >= int(args.stall_frames):
                failure = f"stall_x_{x}"
                break
        if history:
            st = history[0]
            snap = st["snap"]
            screen = st["screen"]
            pre_frames = st["pre_frames"]
            pre_actions = st["pre_actions"]
        else:
            snap = env.dump_state()
            screen = obs
            g_after = to_gray(screen, frame_hw)
            pre_frames = (list(buf) + [g_after])[-stack:]
            pre_actions = list(action_hist)[-stack:]
        print(f"vision-recovery: failure={failure} state={[int(v) for v in env.ram_values(DIAG)]}",
              flush=True)
        roll = recover_from_snapshot(
            env, snap, target_level=int(spec["target_level"]),
            goal_x=-1 if spec["goal_x"] is None else int(spec["goal_x"]),
            beam=int(args.beam), step=int(args.step),
            max_frames=4000, deadline=time.monotonic() + float(args.max_seconds),
            actions=(tuple(int(a, 0) if isinstance(a, str) else int(a)
                           for a in spec["actions"])
                     if spec.get("actions") else DEFAULT_ACTIONS),
            death_mode=str(spec.get("death_mode", "y")),
            x_addr=int(profile.player_x_addr), y_addr=int(profile.player_y_addr),
            scroll_x_addr=int(profile.scroll_x_addr),
            scroll_page_addr=int(profile.scroll_page_addr),
            lives_addr=int(profile.lives_addr), level_addr=int(profile.level_addr),
        )
        print(f"vision-recovery: teacher ok={roll.ok} reason={roll.reason} "
              f"frames={roll.frames} end_x={roll.end_x} "
              f"search={roll.search_elapsed_s:.1f}s", flush=True)
        if not roll.ok:
            return 1
        frames: list[np.ndarray] = []
        acts: list[int] = []
        diag: list[list[int]] = []
        frame_ids: list[int] = []
        env.load_state(snap)
        for bits, count in roll.segments:
            for _ in range(int(count)):
                frames.append(to_gray(screen, frame_hw))
                acts.append(int(bits) & 0xFF)
                diag.append([int(v) for v in env.ram_values(DIAG)])
                frame_ids.append(len(frame_ids))
                screen, *_ = env.step(int(bits) & 0xFF)
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        f = np.stack(frames)
        q = np.zeros(len(f), dtype=np.uint8)
        q[0] = 1
        np.savez_compressed(
            out, F=f, y=np.asarray(acts, dtype=np.uint8),
            diag=np.asarray(diag, dtype=np.int16), query=q,
            pre_frames=np.stack(pre_frames),
            pre_actions=np.asarray(pre_actions, dtype=np.uint8),
            frame_hw=np.asarray(f.shape[1:], dtype=np.int32),
            frame_ids=np.asarray(frame_ids, dtype=np.int32),
            preprocess=np.asarray(PREPROCESS_VERSION),
            traj_id=np.asarray([failure]),
        )
        print(f"saved {out} F={f.shape}")
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
