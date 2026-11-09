#!/usr/bin/env python3
"""验证“模型化启动 + 专家路线”是否仍然一命清关。

    PYTHONPATH=src .venv314/bin/python scripts/verify_boot_route.py \\
        --boot-model models/fc_smb_boot_policy.npz \\
        --route data/routes/supermario_1-1.json

启动按键全部来自 boot 模型；模型第一次给出 Start 后再等 ``--intro-frames``
（游戏固定过场长度）开始回放专家路线。用于判断换启动方式后教师路线是否
仍然有效，以及是否需要重采该关训练数据。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.config import load_profile                # noqa: E402
from fca.decide.local_model import LocalPolicy     # noqa: E402
from fca.route import level_marker_matches, load_route  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--boot-model", default="models/fc_smb_boot_policy.npz")
    ap.add_argument("--route", default="data/routes/supermario_1-1.json")
    ap.add_argument("--intro-frames", type=int, default=180)
    ap.add_argument("--extra-wait", type=int, default=0,
                    help="模型 Start 后额外等待的零输入帧（模拟实时切换抖动）")
    ap.add_argument("--max-boot", type=int, default=300)
    ap.add_argument("--transition-model", default=None,
                    help="清关后用该模型产生过场按键，直到下一关起点")
    ap.add_argument("--next-marker", type=int, default=2)
    ap.add_argument("--max-transition", type=int, default=1800)
    ap.add_argument("--target-level", type=int, default=1)
    ap.add_argument("--start-marker", type=int, default=0)
    ap.add_argument("--use-prefix", action="store_true",
                    help="先回放 route 的 prefix_segments（跨关路线用）")
    args = ap.parse_args(argv)
    profile = load_profile(args.game)
    route = load_route(args.route)
    boot = LocalPolicy(args.boot_model)
    rom = os.path.expanduser(profile.rom)
    from nes_py.nes_env import NESEnv

    env = NESEnv(rom, render_mode="rgb_array")
    try:
        env.reset()
        start_frames = []
        f = 0
        start_at = -1
        prev_bits = 0
        while f < int(args.max_boot):
            ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
            bits = boot.predict(ram, prev_bits)
            if bits:
                start_frames.append(f)
                if start_at < 0:
                    start_at = f
            env.step(bits)
            prev_bits = bits
            f += 1
            if start_at >= 0 and f >= start_at + int(args.intro_frames):
                break
        ram = np.asarray(env.ram_values(
            [0x03AD, 0x03B8, 0x075A, 0x075F, 0x0760]))
        print(f"boot: start_at={start_at} n_start={len(start_frames)} "
              f"switch_f={f} x={int(ram[0])} y={int(ram[1])} lives={int(ram[2])} "
              f"marker={((int(ram[3]) & 0xFF) << 4) | (int(ram[4]) & 0x0F)}",
              flush=True)
        for _ in range(int(args.extra_wait)):
            env.step(0)
            f += 1
        lives0 = int(ram[2])
        max_x = 0
        life_lost = False
        cleared = False
        n = 0
        if args.use_prefix:
            for bits, count in route.get("prefix_segments") or []:
                for _ in range(int(count)):
                    env.step(int(bits) & 0xFF)
                    n += 1
            rv = np.asarray(env.ram_values(
                [0x03AD, 0x03B8, 0x075A, 0x075F, 0x0760]))
            marker = ((int(rv[3]) & 0xFF) << 4) | (int(rv[4]) & 0x0F)
            print(f"prefix: f={n} x={int(rv[0])} y={int(rv[1])} "
                  f"lives={int(rv[2])} marker={marker}", flush=True)
            if int(rv[2]) < lives0:
                life_lost = True
            if marker != int(args.start_marker):
                print(f"prefix: marker={marker} != {args.start_marker}",
                      file=sys.stderr)
                return 1
        for bits, count in route["segments"]:
            for _ in range(int(count)):
                env.step(int(bits) & 0xFF)
                n += 1
                rv = np.asarray(env.ram_values(
                    [0x03AD, 0x071C, 0x071A, 0x075A, 0x075F, 0x0760]))
                wx = int(rv[0]) + int(rv[1]) + 256 * int(rv[2])
                max_x = max(max_x, wx)
                lives = int(rv[3])
                if lives < lives0:
                    life_lost = True
                    print(f"route: LIFE_LOST f={n} wx={wx} lives={lives}", flush=True)
                    break
                marker = ((int(rv[4]) & 0xFF) << 4) | (int(rv[5]) & 0x0F)
                if level_marker_matches(marker, int(args.target_level),
                                        int(args.start_marker)):
                    cleared = True
                    print(f"route: CLEAR f={n} wx={wx} marker={marker} "
                          f"lives={lives}", flush=True)
                    break
            if life_lost or cleared:
                break
        print(f"RESULT clear={cleared} life_lost={life_lost} max_x={max_x} "
              f"frames={n}", flush=True)
        if cleared and args.transition_model:
            from fca.decide.local_model import LocalPolicy as TransitionPolicy
            tp = TransitionPolicy(args.transition_model)
            nonzero = 0
            steps = 0
            reached = False
            prev_bits = 0
            for _ in range(int(args.max_transition)):
                ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
                bits = tp.predict(ram, prev_bits)
                if bits:
                    nonzero += 1
                env.step(bits)
                prev_bits = bits
                steps += 1
                rv = np.asarray(env.ram_values(
                    [0x03AD, 0x03B8, 0x075F, 0x0760]))
                marker = ((int(rv[2]) & 0xFF) << 4) | (int(rv[3]) & 0x0F)
                if (marker == int(args.next_marker) and int(rv[0]) == 40
                        and int(rv[1]) == 176):
                    reached = True
                    break
            print(f"TRANSITION reached={reached} steps={steps} "
                  f"nonzero={nonzero}", flush=True)
            if not reached:
                return 1
        return 0 if (cleared and not life_lost) else 1
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
