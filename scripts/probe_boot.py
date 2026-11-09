#!/usr/bin/env python3
"""标定启动阶段：找出能区分标题/过场/可控游戏的 RAM 字节。

    PYTHONPATH=src .venv314/bin/python scripts/probe_boot.py --game supermario

输出各个标定帧的候选地址值，以及标题帧与游戏帧之间“稳定差异”的地址列表。
只读 RAM，不修改游戏；用于给 GameAdapter 提供 scene 判据。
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

from fca.config import load_profile  # noqa: E402
from fca.replay import apply_boot, boot_frames  # noqa: E402

X_ADDR = 0x03AD
Y_ADDR = 0x03B8
SCROLL_X_ADDR = 0x071C
SCROLL_PAGE_ADDR = 0x071A
LIVES_ADDR = 0x075A
LEVEL_ADDR = 0x075F

CANDIDATES = (0x0770, 0x0771, 0x0772, 0x0773, 0x0774, 0x0775, 0x0776, 0x0777,
              0x07F8, 0x07F9, 0x07FA, 0x07FB, 0x07FC, 0x07FD, 0x07FE, 0x07FF)


def _ram(env):
    return np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)


def _marker(ram):
    return ((int(ram[LEVEL_ADDR]) & 0xFF) << 4) | (int(ram[LEVEL_ADDR + 1]) & 0x0F)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--after", type=int, default=120,
                    help="273 帧 boot 之后再走多少帧零输入")
    ap.add_argument("--trace-every", type=int, default=0,
                    help=">0 时每 N 帧打印一次 x/y/mode/graph/marker")
    args = ap.parse_args(argv)
    profile = load_profile(args.game)
    rom = os.path.expanduser(profile.rom)
    from nes_py.nes_env import NESEnv

    env = NESEnv(rom, render_mode="rgb_array")
    try:
        env.reset()
        frames = []
        target = [0, 30, 60, 89, 90, 92, 120, 200, 270]
        total = boot_frames(profile.boot)
        target = sorted(set(t for t in target if t < total))
        n = 0
        for step in profile.boot:
            for _ in range(int(step.wait)):
                if n in target:
                    frames.append((n, _ram(env).copy()))
                env.step(0)
                n += 1
            for _ in range(int(step.frames)):
                if n in target:
                    frames.append((n, _ram(env).copy()))
                env.step(int(step.bits) & 0xFF)
                n += 1
        for k in range(int(args.after)):
            if n in target or k == 0:
                frames.append((n, _ram(env).copy()))
            if args.trace_every and n % int(args.trace_every) == 0:
                ram = _ram(env)
                print(f"trace f={n} x={int(ram[X_ADDR])} y={int(ram[Y_ADDR])} "
                      f"mode={int(ram[0x0770])} graph={int(ram[0x0772])} "
                      f"marker={_marker(ram)} lives={int(ram[LIVES_ADDR])}",
                      flush=True)
            env.step(0)
            n += 1
        frames.append((n, _ram(env).copy()))

        print("frame  x   y  scroll marker lives  " + " ".join(f"{a:02X}" for a in CANDIDATES))
        for fid, ram in frames:
            scroll = int(ram[SCROLL_X_ADDR]) + 256 * int(ram[SCROLL_PAGE_ADDR])
            print(f"{fid:5d} {int(ram[X_ADDR]):3d} {int(ram[Y_ADDR]):3d} "
                  f"{scroll:5d} {_marker(ram):5d} {int(ram[LIVES_ADDR]):4d}  "
                  + " ".join(f"{int(ram[a]):02X}" for a in CANDIDATES), flush=True)

        title = next(ram for fid, ram in frames if fid == target[-1] if fid == 270)
        game = frames[-1][1]
        diff = [a for a in range(0x0800) if title[a] != game[a]]
        # 只保留游戏帧在一小段窗口内稳定的地址由调用方另行确认；这里按地址分组打印。
        print(f"title_frame=270 game_frame={frames[-1][0]} diff_bytes={len(diff)}")
        print("diff_addrs=" + ",".join(f"0x{a:04X}" for a in diff[:80]))
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
