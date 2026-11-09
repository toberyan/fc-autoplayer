#!/usr/bin/env python3
"""闭环验证：启动策略自己按出 1-1，再交给 1-1 策略，全程无脚本按键。

    PYTHONPATH=src .venv314/bin/python scripts/verify_boot_model.py

与正式入口的口径一致：每帧只读 RAM 并调用本地模型；启动阶段不使用固定
按键序列。训练数据的 1-1 起点是 reset 后第 273 帧，因此模型启动后也切在
同一原生帧号，避免把训练分布外的更早帧喂给关卡策略。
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

from fca.config import load_profile                      # noqa: E402
from fca.decide.local_model import LocalPolicy           # noqa: E402
from fca.route import level_marker_matches              # noqa: E402

SWITCH_FRAME = 273


def _marker(ram) -> int:
    return ((int(ram[0x075F]) & 0xFF) << 4) | (int(ram[0x0760]) & 0x0F)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--boot-model", default="models/fc_smb_boot_policy.npz")
    ap.add_argument("--level-model", default="models/fc_smb_local_policy_aug.npz")
    ap.add_argument("--max-level-frames", type=int, default=3000)
    ap.add_argument("--switch-frame", type=int, default=SWITCH_FRAME)
    args = ap.parse_args(argv)
    profile = load_profile(args.game)
    boot = LocalPolicy(args.boot_model)
    level = LocalPolicy(args.level_model)
    rom = os.path.expanduser(profile.rom)
    from nes_py.nes_env import NESEnv

    env = NESEnv(rom, render_mode="rgb_array")
    try:
        env.reset()
        start_frames = []
        mode1_frame = -1
        f = 0
        prev_bits = 0
        while f < int(args.switch_frame):
            ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
            bits = boot.predict(ram, prev_bits)
            if bits:
                start_frames.append(f)
            env.step(bits)
            prev_bits = bits
            f += 1
            if mode1_frame < 0 and int(np.asarray(env.ram_values([0x0770]))[0]) == 1:
                mode1_frame = f
        ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
        print(f"boot: start_predictions={start_frames[:8]} "
              f"n_start={len(start_frames)} mode1_at={mode1_frame} "
              f"state x={int(ram[0x03AD])} y={int(ram[0x03B8])} "
              f"marker={_marker(ram)} lives={int(ram[0x075A])}", flush=True)

        lives0 = int(ram[0x075A])
        life_lost = False
        cleared = False
        max_x = 0
        prev_bits = 0
        for i in range(1, int(args.max_level_frames) + 1):
            ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
            bits = level.predict(ram, prev_bits)
            env.step(bits)
            prev_bits = bits
            nxt = np.asarray(env.ram_values(
                [0x03AD, 0x03B8, 0x071C, 0x071A, 0x075A, 0x075F, 0x0760]))
            wx = int(nxt[0]) + int(nxt[2]) + 256 * int(nxt[3])
            max_x = max(max_x, wx)
            lives = int(nxt[4])
            if lives < lives0 and not life_lost:
                life_lost = True
                print(f"level: LIFE_LOST at f={i} wx={wx} lives={lives}", flush=True)
                break
            marker = ((int(nxt[5]) & 0xFF) << 4) | (int(nxt[6]) & 0x0F)
            if level_marker_matches(marker, 1, 0):
                cleared = True
                print(f"level: CLEAR at f={i} wx={wx} marker={marker} lives={lives}",
                      flush=True)
                break
            if i % 300 == 0:
                print(f"level: f={i} wx={wx} y={int(nxt[1])} marker={marker} "
                      f"lives={lives}", flush=True)
        print(f"RESULT clear={cleared} life_lost={life_lost} max_x={max_x} "
              f"lives0={lives0}", flush=True)
        return 0 if (cleared and not life_lost) else 1
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
