#!/usr/bin/env python3
"""单关学生模型的闭环验收：从 route 的 prefix 起点开始，模型逐帧操作到清关。

与 ``play_campaign.py`` 的区别是不经过内核：直接在 nes-py 上跑，用于快速确认
“这个权重能不能在它被训练的那条路线上自己走完”。训练数据契约（X=该帧 RAM，
y=把状态推到下一帧的按键）与实时内核一致：``predict(ram_t)`` 的动作在 t+1 生效。

    FCA_GAMES=configs/games_reference.toml PYTHONPATH=src \\
      .venv314/bin/python scripts/eval_level_model.py \\
        --model models/reference_1-3_normal.npz \\
        --route data/routes/reference_1-3.json --max-frames 6000

退出码：0=清关且零掉命；1=未清关/掉命；2=参数/模型/ROM 错误。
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

from fca.config import load_profile                    # noqa: E402
from fca.decide.local_model import LocalPolicy, LocalPolicyError  # noqa: E402
from fca.live import life_dropped                       # noqa: E402
from fca.replay import apply_boot                       # noqa: E402
from fca.route import RouteError, load_route             # noqa: E402

X_ADDR = 0x03AD
Y_ADDR = 0x03B8
SCROLL_X_ADDR = 0x071C
SCROLL_PAGE_ADDR = 0x071A
LIVES_ADDR = 0x075A
LEVEL_ADDR = 0x075F


def _parse(argv):
    ap = argparse.ArgumentParser(prog="eval_level_model.py")
    ap.add_argument("--game", default="supermario_reference")
    ap.add_argument("--model", required=True)
    ap.add_argument("--route", required=True)
    ap.add_argument("--max-frames", type=int, default=6000)
    ap.add_argument("--rom", default=None)
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = _parse(argv)
    try:
        route = load_route(args.route)
    except RouteError as exc:
        print(f"eval: {exc}", file=sys.stderr)
        return 2
    game = str(route["game"])
    try:
        profile = load_profile(game)
    except (KeyError, OSError) as exc:
        print(f"eval: 读不到配置：{exc}", file=sys.stderr)
        return 2
    try:
        policy = LocalPolicy(args.model)
    except LocalPolicyError as exc:
        print(f"eval: {exc}", file=sys.stderr)
        return 2

    rom = os.path.expanduser(args.rom or profile.rom)
    if not Path(rom).is_file():
        print(f"eval: ROM 不存在：{rom}", file=sys.stderr)
        return 2
    from nes_py.nes_env import NESEnv
    env = NESEnv(rom, render_mode="rgb_array")
    addrs = [X_ADDR, Y_ADDR, SCROLL_X_ADDR, SCROLL_PAGE_ADDR, LIVES_ADDR,
             LEVEL_ADDR, LEVEL_ADDR + 1]
    try:
        env.reset()
        apply_boot(env, list(profile.boot))
        for bits, count in route.get("prefix_segments") or []:
            for _ in range(int(count)):
                env.step(int(bits) & 0xFF)
        rv = [int(v) for v in env.ram_values(addrs)]
        marker = ((rv[5] & 0xFF) << 4) | (rv[6] & 0x0F)
        start_marker = int(route.get("start_marker", marker))
        if marker != start_marker:
            print(f"eval: 起点 marker={marker} != {start_marker}（prefix 不一致）",
                  file=sys.stderr)
            return 2
        if "start_x" in route and int(rv[0]) != int(route["start_x"]):
            print(f"eval: 起点 x={int(rv[0])} != {route['start_x']}",
                  file=sys.stderr)
            return 2
        if "start_y" in route and int(rv[1]) != int(route["start_y"]):
            print(f"eval: 起点 y={int(rv[1])} != {route['start_y']}",
                  file=sys.stderr)
            return 2
        target = None
        from fca.route import load_level_entry
        try:
            target = int(load_level_entry(game, str(route["level"]))["target_level"])
        except (KeyError, OSError, RouteError):
            target = None
        lives0 = int(rv[4])
        prev_lives = lives0
        prev_bits = 0
        max_wx = 0
        end_wx = 0
        life_lost = False
        clear = False
        frames = 0
        for frames in range(1, int(args.max_frames) + 1):
            ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
            bits = int(policy.predict(ram, prev_bits)) & 0xFF
            env.step(bits)
            prev_bits = bits
            rv = [int(v) for v in env.ram_values(addrs)]
            scroll = rv[2] + 256 * rv[3]
            end_wx = rv[0] + scroll
            max_wx = max(max_wx, end_wx)
            marker = ((rv[5] & 0xFF) << 4) | (rv[6] & 0x0F)
            if life_dropped(prev_lives, rv[4]):
                life_lost = True
                prev_lives = rv[4]
                break
            prev_lives = rv[4]
            if target is not None and marker == target:
                clear = True
                break
            if not args.quiet and frames % 300 == 0:
                print(f"eval: frame={frames} wx={end_wx} marker={marker}",
                      file=sys.stderr, flush=True)
    finally:
        env.close()
    out = {
        "level": str(route["level"]),
        "model": args.model,
        "clear": bool(clear),
        "life_lost": bool(life_lost),
        "frames": int(frames),
        "max_wx": int(max_wx),
        "end_wx": int(end_wx),
        "lives_start": int(lives0),
        "lives_final": int(prev_lives),
        "target_level": target,
    }
    print(json.dumps(out, separators=(",", ":")), flush=True)
    return 0 if clear and not life_lost else 1


if __name__ == "__main__":
    raise SystemExit(main())
