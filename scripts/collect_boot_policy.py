#!/usr/bin/env python3
"""采集启动/标题阶段的模型数据（离线教师规则，不修改游戏内存）。

标签规则（只用 RAM，可审计）：
  * ``$0770 == 0``（标题/未开始）且 ``$0772 >= 3``（标题已加载）→ Start；
  * 其它帧 → 0。
之所以不按固定帧号标 Start，是为了让策略只依赖 RAM 场景，而不是录像步号。

    PYTHONPATH=src .venv314/bin/python scripts/collect_boot_policy.py \\
        --out data/local_policy/smb_boot.npz

输出：X (N,2048) uint8、y (N,) uint8、frame (N,) int32、diag (N,9) int16。
N 覆盖从 reset 到 ``--frames``（默认 340）的逐帧样本。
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

from fca.act.buttons import pack  # noqa: E402
from fca.config import load_profile  # noqa: E402

X_ADDR = 0x03AD
Y_ADDR = 0x03B8
SCROLL_X_ADDR = 0x071C
SCROLL_PAGE_ADDR = 0x071A
LIVES_ADDR = 0x075A
LEVEL_ADDR = 0x075F
MODE_ADDR = 0x0770
GRAPH_ADDR = 0x0772

DIAG_ADDRS = [X_ADDR, Y_ADDR, SCROLL_X_ADDR, SCROLL_PAGE_ADDR, LIVES_ADDR,
              LEVEL_ADDR, LEVEL_ADDR + 1, MODE_ADDR, GRAPH_ADDR]
START = pack("start")


def teacher_bits(ram) -> int:
    """标题已加载且尚未开始 → Start；否则 0。"""
    return START if (int(ram[MODE_ADDR]) == 0 and int(ram[GRAPH_ADDR]) >= 3) else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--out", default="data/local_policy/smb_boot.npz")
    ap.add_argument("--frames", type=int, default=340)
    ap.add_argument("--rom", default=None)
    args = ap.parse_args(argv)
    try:
        profile = load_profile(args.game)
    except Exception as exc:  # noqa: BLE001
        print(f"collect-boot: {exc}", file=sys.stderr)
        return 2
    rom = os.path.expanduser(args.rom or profile.rom)
    if not Path(rom).is_file():
        print(f"collect-boot: ROM 不存在：{rom}", file=sys.stderr)
        return 2
    from nes_py.nes_env import NESEnv

    env = NESEnv(rom, render_mode="rgb_array")
    try:
        env.reset()
        xs, ys, frames, diag = [], [], [], []
        started_at = -1
        for i in range(int(args.frames)):
            ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
            bits = teacher_bits(ram)
            xs.append(ram.copy())
            ys.append(bits)
            frames.append(i)
            diag.append([int(v) for v in env.ram_values(DIAG_ADDRS)])
            if bits and started_at < 0:
                started_at = i
            env.step(bits)
        final = np.asarray(env.ram_values(DIAG_ADDRS))
        x, y = int(final[0]), int(final[1])
        marker = ((int(final[5]) & 0xFF) << 4) | (int(final[6]) & 0x0F)
        mode, graph = int(final[7]), int(final[8])
        print(f"collect-boot: frames={len(ys)} start_at={started_at} "
              f"final x={x} y={y} marker={marker} mode={mode} graph={graph}")
        if mode != 1 or marker != 0 or started_at < 0:
            print("collect-boot: 采集轨迹未进入可操作关卡", file=sys.stderr)
            return 1
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            X=np.asarray(xs, dtype=np.uint8),
            y=np.asarray(ys, dtype=np.uint8),
            frame=np.asarray(frames, dtype=np.int32),
            diag=np.asarray(diag, dtype=np.int16),
        )
        print(f"collect-boot: saved {out} start_rows={int(np.count_nonzero(ys))}")
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
