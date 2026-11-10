#!/usr/bin/env python3
"""逐帧原子回放 FM2（不经过实时内核），验证 TAS 与目标 ROM 是否同步。

    PYTHONPATH=src .venv314/bin/python scripts/replay_tas.py \
        --fm2 /tmp/happylee_mars608-smb-warpless.fm2 --max-frames 8000

与 ``replay_fm2.py`` 的区别：每个 FM2 输入恰好对应一次 ``env.step``，不依赖
实时 socket/ttl；并在 marker/生命变化时立即记录。同步的判据不是“跑完”，
而是 marker 序列与关卡/子区域事件吻合。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.config import load_profile  # noqa: E402
from fca.fm2 import parse_fm2       # noqa: E402

X_ADDR = 0x03AD
Y_ADDR = 0x03B8
SCROLL_X_ADDR = 0x071C
SCROLL_PAGE_ADDR = 0x071A
LIVES_ADDR = 0x075A
LEVEL_ADDR = 0x075F


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--fm2", required=True)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0,
                    help="播放前插入的零输入帧，用于对齐 FCEUX 开机时序")
    ap.add_argument("--every", type=int, default=300)
    ap.add_argument("--report", default=None)
    ap.add_argument("--rom", default=None, help="覆盖 ROM（匹配 TAS 的参考 ROM）")
    args = ap.parse_args(argv)
    profile = load_profile(args.game)
    inputs = parse_fm2(args.fm2)
    if not inputs:
        print("tas: FM2 没有输入", file=sys.stderr)
        return 2
    total = len(inputs) if not args.max_frames else min(len(inputs), args.max_frames)
    print(f"tas: inputs={len(inputs)} replay={total}", flush=True)
    from nes_py.nes_env import NESEnv

    rom = os.path.expanduser(args.rom or profile.rom)
    env = NESEnv(rom, render_mode="rgb_array")
    addrs = [X_ADDR, Y_ADDR, SCROLL_X_ADDR, SCROLL_PAGE_ADDR, LIVES_ADDR,
             LEVEL_ADDR, LEVEL_ADDR + 1]
    events = []
    prev_marker = None
    prev_lives = None
    lives0 = None
    max_wx = 0
    try:
        env.reset()
        for _ in range(max(0, int(args.offset))):
            env.step(0)
        for i, bits in enumerate(inputs[:total]):
            env.step(int(bits) & 0xFF)
            rv = [int(v) for v in env.ram_values(addrs)]
            wx = rv[0] + rv[2] + 256 * rv[3]
            marker = ((rv[5] & 0xFF) << 4) | (rv[6] & 0x0F)
            lives = rv[4]
            if lives0 is None:
                lives0 = lives
                prev_lives = lives
                prev_marker = marker
            max_wx = max(max_wx, wx)
            if marker != prev_marker or lives != prev_lives:
                ev = {"frame": i, "marker": marker, "lives": lives,
                      "x": rv[0], "y": rv[1], "wx": wx}
                events.append(ev)
                print(f"EVENT {json.dumps(ev)}", flush=True)
                prev_marker = marker
                prev_lives = lives
            if i % max(1, args.every) == 0:
                print(f"f={i:6d} wx={wx:5d} y={rv[1]:3d} marker={marker:3d} "
                      f"lives={lives}", flush=True)
            if lives0 is not None and lives < lives0:
                print(f"tas: LIFE_LOST at f={i} wx={wx}", flush=True)
                break
        frames_done = min(total, locals().get('i', -1) + 1)
        print(f"tas: END frames={frames_done} max_wx={max_wx} "
              f"lives0={lives0} lives_final={prev_lives} events={len(events)}",
              flush=True)
        if args.report:
            Path(args.report).write_text(
                json.dumps({"frames": frames_done, "max_wx": max_wx,
                            "lives0": lives0, "events": events},
                           ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8")
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
