#!/usr/bin/env python3
"""标定启动按键时机：Start 最早可以在第几帧按下。

对每个候选 wait 值：reset → 等 wait 帧 → Start 3 帧 → 等 180 帧，读取
x/y/$0770/marker。用于确认模型化 boot 能否用“游戏模式字节”而不是固定帧号触发。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.act.buttons import pack  # noqa: E402
from fca.config import load_profile  # noqa: E402

X_ADDR = 0x03AD
Y_ADDR = 0x03B8
LEVEL_ADDR = 0x075F
MODE_ADDR = 0x0770
GRAPH_ADDR = 0x0772


def _state(env) -> str:
    rv = [int(v) for v in env.ram_values(
        [X_ADDR, Y_ADDR, LEVEL_ADDR, LEVEL_ADDR + 1, MODE_ADDR, GRAPH_ADDR])]
    marker = ((rv[2] & 0xFF) << 4) | (rv[3] & 0x0F)
    return (f"x={rv[0]:3d} y={rv[1]:3d} marker={marker} "
            f"mode={rv[4]} graph={rv[5]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--waits", type=int, nargs="+", default=[0, 15, 30, 45, 60, 75, 90])
    ap.add_argument("--press", type=int, default=3)
    ap.add_argument("--after", type=int, default=190)
    args = ap.parse_args(argv)
    profile = load_profile(args.game)
    from nes_py.nes_env import NESEnv

    env = NESEnv(os.path.expanduser(profile.rom), render_mode="rgb_array")
    try:
        for wait in args.waits:
            env.reset()
            for _ in range(int(wait)):
                env.step(0)
            pressed = 0
            for _ in range(int(args.press)):
                env.step(pack("start"))
                pressed += 1
            for _ in range(int(args.after)):
                env.step(0)
            print(f"wait={wait:3d} press={pressed} after={args.after} "
                  f"{_state(env)}", flush=True)
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
