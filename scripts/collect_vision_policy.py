#!/usr/bin/env python3
"""采集纯视觉策略数据：动作前的游戏画面 + 该帧按键。

    PYTHONPATH=src .venv314/bin/python scripts/collect_vision_policy.py \\
        --route data/routes/supermario_1-1.json \\
        --out data/local_policy/smb_1-1_vision.npz

输出 F (N,60,64) uint8 灰度（240x256 每 4 像素取均值）、y、diag。
运行时模型只看连续 4 帧 F；RAM 只用于离线诊断/验收，不进入控制输入。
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
from fca.route import RouteError, load_level_entry, load_route  # noqa: E402
from fca.vision import PREPROCESS_VERSION, to_gray  # noqa: E402

DIAG_ADDRS = [0x03AD, 0x03B8, 0x071C, 0x071A, 0x075A, 0x075F, 0x0760]


def _parse(argv):
    ap = argparse.ArgumentParser(prog="collect_vision_policy.py")
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--route", default="data/routes/supermario_1-1.json")
    ap.add_argument("--out", default="data/local_policy/smb_1-1_vision.npz")
    ap.add_argument("--downsample", type=int, default=4,
                    help="240x256 每 N 像素取均值；4->60x64，2->120x128")
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--start-marker", type=int, default=-1)
    ap.add_argument("--start-x", type=int, default=None)
    ap.add_argument("--start-y", type=int, default=None)
    ap.add_argument("--max-wait", type=int, default=1800)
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
        route = load_route(args.route)
        spec = load_level_entry(args.game, str(route.get("level", "1-1")))
        prefix_path = args.prefix if args.prefix is not None else spec.get("prefix")
        start_marker = (args.start_marker if args.start_marker >= 0
                        else int(spec.get("start_marker", -1)))
        start_x = args.start_x if args.start_x is not None else spec.get("start_x")
        start_y = args.start_y if args.start_y is not None else spec.get("start_y")
        prefix = load_route(prefix_path) if prefix_path else None
    except (KeyError, OSError, RouteError, ValueError) as exc:
        print(f"vision-collect: {exc}", file=sys.stderr)
        return 2
    rom = os.path.expanduser(args.rom or profile.rom)
    if not Path(rom).is_file():
        print(f"vision-collect: ROM 不存在：{rom}", file=sys.stderr)
        return 2
    try:
        from nes_py.nes_env import NESEnv
    except ImportError as exc:
        print(f"vision-collect: 需要 nes-py（.venv314）：{exc}", file=sys.stderr)
        return 2

    ds = max(1, int(args.downsample))
    frame_hw = (240 // ds, 256 // ds)
    env = NESEnv(rom, render_mode="rgb_array")
    frames: list[np.ndarray] = []
    actions: list[int] = []
    diag: list[list[int]] = []
    try:
        env.reset()
        obs = _boot_obs(env, profile.boot)
        if prefix is not None:
            for bits, count in prefix["segments"]:
                for _ in range(int(count)):
                    obs, *_ = env.step(int(bits) & 0xFF)
        if start_marker >= 0:
            ok = False
            for _ in range(max(1, int(args.max_wait))):
                rv = [int(v) for v in env.ram_values(DIAG_ADDRS)]
                marker = ((rv[5] & 0xFF) << 4) | (rv[6] & 0x0F)
                if (marker == start_marker
                        and (start_x is None or rv[0] == start_x)
                        and (start_y is None or rv[1] == start_y)):
                    ok = True
                    break
                obs, *_ = env.step(0)
            if not ok:
                print(f"vision-collect: 等待起点 marker={start_marker} 超时",
                      file=sys.stderr)
                return 2
        for bits, count in route["segments"]:
            for _ in range(int(count)):
                frames.append(to_gray(obs, frame_hw))
                actions.append(int(bits) & 0xFF)
                diag.append([int(v) for v in env.ram_values(DIAG_ADDRS)])
                obs, *_ = env.step(int(bits) & 0xFF)
    finally:
        env.close()

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    f = np.stack(frames)
    np.savez_compressed(out, F=f, y=np.asarray(actions, dtype=np.uint8),
                        diag=np.asarray(diag, dtype=np.int16),
                        frame_hw=np.asarray(f.shape[1:], dtype=np.int32),
                        frame_ids=np.arange(len(f), dtype=np.int32),
                        preprocess=np.asarray(PREPROCESS_VERSION),
                        traj_id=np.asarray([str(route.get("level", "1-1"))]))
    print(f"saved {out} F={f.shape} classes="
          f"{dict(zip(*[x.tolist() for x in np.unique(actions, return_counts=True)]))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
