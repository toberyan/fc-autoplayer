#!/usr/bin/env python3
"""策略数据增广：对 route 每一帧注入 1~N 帧替代动作，标签取 route 的后续动作。

    PYTHONPATH=src .venv314/bin/python scripts/augment_policy_data.py \\
        --route data/routes/supermario_1-1.json \\
        --out data/local_policy/smb_1-1_aug.npz \\
        --stride 1 --lengths 1 2 3 6

这是轻量 DAgger：不跑整关 beam search，而是在专家轨迹的每个快照上模拟
“按错 1~N 帧”，把偏离后的 RAM 状态与“专家下一帧动作”配对。它专门修复
本地模型最脆弱的形态——闭环中一次按键偏差就再也回不到专家轨迹。

输出字段同 ``collect_local_policy.py``：X (N,2048) uint8、y、diag。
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

from fca.config import load_profile          # noqa: E402
from fca.replay import apply_boot            # noqa: E402
from fca.route import load_route             # noqa: E402

DIAG_ADDRS = [0x03AD, 0x03B8, 0x071C, 0x071A, 0x075A, 0x075F, 0x0760]
DEFAULT_ACTIONS = [0x00, 0x80, 0x82, 0x81, 0x83, 0x40, 0x42]


def _parse(argv):
    ap = argparse.ArgumentParser(prog="augment_policy_data.py")
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--route", default="data/routes/supermario_1-1.json")
    ap.add_argument("--out", default="data/local_policy/smb_1-1_aug.npz")
    ap.add_argument("--stride", type=int, default=1, help="每隔多少帧取一个快照")
    ap.add_argument("--lengths", nargs="+", type=int, default=[1, 2, 3, 6])
    ap.add_argument("--actions", nargs="+", default=[hex(a) for a in DEFAULT_ACTIONS])
    ap.add_argument("--prefix", default=None,
                    help="先回放的前置 route（例如 1-1 到 1-2）")
    ap.add_argument("--start-marker", type=int, default=-1)
    ap.add_argument("--start-x", type=int, default=None)
    ap.add_argument("--start-y", type=int, default=None)
    ap.add_argument("--max-wait", type=int, default=1800)
    ap.add_argument("--rom", default=None)
    return ap.parse_args(argv)


def _frames(route) -> list[int]:
    out: list[int] = []
    for bits, count in route["segments"]:
        out.extend([int(bits) & 0xFF] * int(count))
    return out


def main(argv=None) -> int:
    args = _parse(argv)
    try:
        profile = load_profile(args.game)
        route = json.loads(Path(args.route).read_text())
        if "segments" not in route:
            raise ValueError(f"{args.route} 缺 segments")
        prefix = (json.loads(Path(args.prefix).read_text())
                  if args.prefix else None)
        if prefix is not None and "segments" not in prefix:
            raise ValueError(f"{args.prefix} 缺 segments")
    except Exception as exc:  # noqa: BLE001
        print(f"augment: {exc}", file=sys.stderr)
        return 2
    rom = os.path.expanduser(args.rom or profile.rom)
    if not Path(rom).is_file():
        print(f"augment: ROM 不存在：{rom}", file=sys.stderr)
        return 2
    try:
        from nes_py.nes_env import NESEnv
    except ImportError as exc:
        print(f"augment: 需要 nes-py（用 .venv314/bin/python）：{exc}", file=sys.stderr)
        return 2

    acts = [int(a, 0) & 0xFF for a in args.actions]
    lengths = sorted({max(1, int(k)) for k in args.lengths})
    stride = max(1, int(args.stride))
    actions = _frames(route)
    n = len(actions)
    print(f"augment: route_frames={n} stride={stride} lengths={lengths} "
          f"actions={[hex(a) for a in acts]}", file=sys.stderr)

    env = NESEnv(rom, render_mode="rgb_array")
    xs: list[np.ndarray] = []
    ys: list[int] = []
    diag: list[list[int]] = []
    try:
        env.reset()
        apply_boot(env, profile.boot)
        if prefix is not None:
            for bits, count in prefix["segments"]:
                for _ in range(int(count)):
                    env.step(int(bits) & 0xFF)
        if args.start_marker >= 0:
            ok = False
            for _ in range(max(1, int(args.max_wait))):
                rv = [int(v) for v in env.ram_values(DIAG_ADDRS)]
                marker = ((rv[5] & 0xFF) << 4) | (rv[6] & 0x0F)
                if (marker == args.start_marker
                        and (args.start_x is None or rv[0] == args.start_x)
                        and (args.start_y is None or rv[1] == args.start_y)):
                    ok = True
                    break
                env.step(0)
            if not ok:
                print(f"augment: 等待 start_marker={args.start_marker} 超时",
                      file=sys.stderr)
                return 2
        lives0 = int(env.ram_values([profile.lives_addr])[0])
        for t in range(n):
            ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
            xs.append(ram.copy())
            ys.append(actions[t])
            diag.append([int(v) for v in env.ram_values(DIAG_ADDRS)])
            if t % stride == 0:
                snap = env.dump_state()
                for alt in acts:
                    for k in lengths:
                        env.load_state(snap)
                        alive = True
                        for _ in range(k):
                            env.step(alt)
                            if int(env.ram_values([profile.lives_addr])[0]) < lives0:
                                alive = False
                                break
                        if not alive:
                            continue
                        ram2 = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
                        xs.append(ram2.copy())
                        ys.append(actions[min(n - 1, t + k)])
                        diag.append([int(v) for v in env.ram_values(DIAG_ADDRS)])
                env.load_state(snap)
            env.step(actions[t])
    finally:
        env.close()

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    x = np.stack(xs)
    y = np.asarray(ys, dtype=np.uint8)
    d = np.asarray(diag, dtype=np.int16)
    np.savez_compressed(out, X=x, y=y, diag=d)
    uniq, counts = np.unique(y, return_counts=True)
    print(f"saved {out} X={x.shape} classes="
          f"{dict(zip((int(u) for u in uniq), (int(c) for c in counts)))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
