#!/usr/bin/env python3
"""验证“模型启动 + 前置路线 + 关卡模型”的闭环。

    PYTHONPATH=src .venv314/bin/python scripts/verify_policy_run.py \\
        --route data/routes/supermario_1-2.json \\
        --policy-model models/fc_smb_local_policy_1-2.npz \\
        --start-marker 2 --target-level 3

前置路线来自 ``--route`` 的 ``prefix_segments``（1-1 路线 + 等待到 1-2 起点）。
启动按键来自 boot 模型；前置路线是离线教师；进入关卡后所有按键来自策略模型。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.config import load_profile                    # noqa: E402
from fca.decide.local_model import LocalPolicy         # noqa: E402
from fca.route import level_marker_matches, load_route  # noqa: E402

X_ADDR = 0x03AD
Y_ADDR = 0x03B8
SCROLL_X_ADDR = 0x071C
SCROLL_PAGE_ADDR = 0x071A
LIVES_ADDR = 0x075A
LEVEL_ADDR = 0x075F


def _state(env):
    rv = [int(v) for v in env.ram_values(
        [X_ADDR, Y_ADDR, SCROLL_X_ADDR, SCROLL_PAGE_ADDR, LIVES_ADDR,
         LEVEL_ADDR, LEVEL_ADDR + 1])]
    wx = rv[0] + rv[2] + 256 * rv[3]
    marker = ((rv[5] & 0xFF) << 4) | (rv[6] & 0x0F)
    return rv[0], rv[1], wx, marker, rv[4]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--route", required=True)
    ap.add_argument("--boot-model", default="models/fc_smb_boot_policy.npz")
    ap.add_argument("--policy-model", required=True)
    ap.add_argument("--start-marker", type=int, required=True)
    ap.add_argument("--target-level", type=int, required=True)
    ap.add_argument("--intro-frames", type=int, default=180)
    ap.add_argument("--max-frames", type=int, default=4000)
    ap.add_argument("--trace-every", type=int, default=0)
    ap.add_argument("--teacher-force", action="store_true",
                    help="回放教师动作，只比较策略预测与标签，不闭环")
    args = ap.parse_args(argv)
    profile = load_profile(args.game)
    route = load_route(args.route)
    boot = LocalPolicy(args.boot_model)
    policy = LocalPolicy(args.policy_model)
    from nes_py.nes_env import NESEnv

    env = NESEnv(os.path.expanduser(profile.rom), render_mode="rgb_array")
    try:
        env.reset()
        start_at = -1
        f = 0
        while f < 400:
            ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
            bits = boot.predict(ram)
            if bits and start_at < 0:
                start_at = f
            env.step(bits)
            f += 1
            if start_at >= 0 and f >= start_at + int(args.intro_frames):
                break
        if start_at < 0:
            print("verify: boot 模型没有 Start", file=sys.stderr)
            return 2
        n = 0
        for bits, count in route.get("prefix_segments") or []:
            for _ in range(int(count)):
                env.step(int(bits) & 0xFF)
                n += 1
        x, y, wx, marker, lives0 = _state(env)
        print(f"prefix f={n} x={x} y={y} marker={marker} lives={lives0}",
              flush=True)
        if marker != int(args.start_marker):
            print(f"verify: prefix marker={marker} != {args.start_marker}",
                  file=sys.stderr)
            return 2
        prev_bits = 0
        if args.teacher_force:
            frames = 0
            mismatches = 0
            shown = 0
            cleared = False
            prev_lives = lives0
            for seg_bits, seg_count in route["segments"]:
                for _ in range(int(seg_count)):
                    ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
                    pred = int(policy.predict(ram, prev_bits)) & 0xFF
                    label = int(seg_bits) & 0xFF
                    x, y, wx, marker, lives = _state(env)
                    if pred != label:
                        mismatches += 1
                        if shown < 20:
                            shown += 1
                            print(f"MISMATCH f={frames} x={x} y={y} wx={wx} "
                                  f"pred=0x{pred:02X} label=0x{label:02X}",
                                  flush=True)
                    env.step(label)
                    prev_bits = label
                    frames += 1
                    x, y, wx, marker, lives = _state(env)
                    if lives < prev_lives:
                        print(f"teacher: LIFE_LOST f={frames} wx={wx}", flush=True)
                        break
                    prev_lives = lives
                    if level_marker_matches(marker, int(args.target_level),
                                            int(args.start_marker)):
                        cleared = True
                        print(f"teacher: CLEAR f={frames} wx={wx} marker={marker}",
                              flush=True)
                        break
                if cleared or lives < prev_lives:
                    break
            print(f"RESULT teacher_force=True clear={cleared} frames={frames} "
                  f"mismatches={mismatches}", flush=True)
            return 0 if cleared and mismatches == 0 else 1
        frames = 0
        max_x = 0
        cleared = False
        prev_lives = lives0
        while frames < int(args.max_frames):
            ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
            bits = int(policy.predict(ram, prev_bits)) & 0xFF
            env.step(bits)
            prev_bits = bits
            frames += 1
            x, y, wx, marker, lives = _state(env)
            max_x = max(max_x, wx)
            if args.trace_every and frames % int(args.trace_every) == 0:
                print(f"trace f={frames} bits=0x{bits:02X} x={x} y={y} "
                      f"wx={wx} marker={marker} lives={lives}", flush=True)
            if lives < prev_lives:
                print(f"policy: LIFE_LOST f={frames} wx={wx}", flush=True)
                return 1
            prev_lives = lives
            if level_marker_matches(marker, int(args.target_level),
                                    int(args.start_marker)):
                cleared = True
                print(f"policy: CLEAR f={frames} wx={wx} marker={marker} "
                      f"lives={lives}", flush=True)
                break
            if frames % 300 == 0:
                print(f"policy: f={frames} wx={wx} y={y} marker={marker} "
                      f"lives={lives}", flush=True)
        print(f"RESULT clear={cleared} frames={frames} max_x={max_x} "
              f"lives0={lives0}", flush=True)
        return 0 if cleared else 1
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
