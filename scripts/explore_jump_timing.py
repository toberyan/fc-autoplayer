#!/usr/bin/env python3
"""局部动作时序网格搜索：从 route 末尾状态出发，枚举“等待/跳跃/尾随”时序。

用于 beam 因状态去重或 x 贪心错过的机制（例如 1-3 的垂直移动平台）。
不修改游戏；每个候选先从同一快照恢复，评分取最大相机滚动/世界 x/终点 marker。

    PYTHONPATH=src .venv314/bin/python scripts/explore_jump_timing.py \
        --route /tmp/supermario_1-3_f470.json \\
        --base "right+B:20;right+jump:24" \\
        --wait 0 120 2 --jump 1 24 1 --tail 160 --target-marker 4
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

from fca.act.buttons import bit            # noqa: E402
from fca.config import load_profile        # noqa: E402
from fca.replay import apply_boot          # noqa: E402
from fca.route import load_route           # noqa: E402

X_ADDR = 0x03AD
Y_ADDR = 0x03B8
SCROLL_X_ADDR = 0x071C
SCROLL_PAGE_ADDR = 0x071A
LIVES_ADDR = 0x075A
LEVEL_ADDR = 0x075F


def _bits(spec: str) -> int:
    if spec.lower().startswith("0x") or spec.isdigit():
        return int(spec, 0) & 0xFF
    out = 0
    for name in spec.replace("+", ",").replace("|", ",").split(","):
        if name.strip():
            out |= bit(name.strip())
    return out


def _phases(script: str) -> list[tuple[int, int]]:
    out = []
    for part in script.split(";"):
        if not part.strip():
            continue
        spec, _, count = part.partition(":")
        out.append((_bits(spec.strip()), int(count)))
    return out


def _state(env):
    rv = [int(v) for v in env.ram_values(
        [X_ADDR, Y_ADDR, SCROLL_X_ADDR, SCROLL_PAGE_ADDR, LIVES_ADDR,
         LEVEL_ADDR, LEVEL_ADDR + 1])]
    scroll = rv[2] + 256 * rv[3]
    marker = ((rv[5] & 0xFF) << 4) | (rv[6] & 0x0F)
    return rv[0], rv[1], scroll, marker, rv[4]


def _run(env, phases, best, target):
    tag = None
    for bits, count in phases:
        for _ in range(int(count)):
            env.step(int(bits) & 0xFF)
            x, y, scroll, marker, lives = _state(env)
            score = (scroll, x + scroll)
            if score > best["score"]:
                best.update(score=score, scroll=scroll, wx=x + scroll,
                            x=x, y=y, marker=marker, lives=lives, tag=tag)
            if target >= 0 and marker == target:
                best.update(score=(10**9, 10**9), scroll=scroll,
                            wx=x + scroll, x=x, y=y, marker=marker, lives=lives,
                            tag=tag)
                return True
    return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--route", required=True)
    ap.add_argument("--base", default="", help="已在 route 之后应用的基础时序")
    ap.add_argument("--wait", nargs=3, type=int, default=[0, 120, 2],
                    metavar=("START", "END", "STEP"))
    ap.add_argument("--jump", nargs=3, type=int, default=[1, 24, 1],
                    metavar=("START", "END", "STEP"))
    ap.add_argument("--tail", type=int, default=160)
    ap.add_argument("--target-marker", type=int, default=-1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    profile = load_profile(args.game)
    route = load_route(args.route)
    from nes_py.nes_env import NESEnv

    env = NESEnv(os.path.expanduser(profile.rom), render_mode="rgb_array")
    try:
        env.reset()
        apply_boot(env, profile.boot)
        for bits, count in route.get("prefix_segments") or []:
            for _ in range(int(count)):
                env.step(int(bits) & 0xFF)
        for bits, count in route["segments"]:
            for _ in range(int(count)):
                env.step(int(bits) & 0xFF)
        base = _phases(args.base)
        for bits, count in base:
            for _ in range(int(count)):
                env.step(int(bits) & 0xFF)
        snap = env.dump_state()
        start = _state(env)
        print(f"start x={start[0]} y={start[1]} scroll={start[2]} "
              f"marker={start[3]} lives={start[4]}", flush=True)
        best = {"score": (-1, -1), "scroll": -1, "wx": -1, "x": -1, "y": -1,
                "marker": -1, "lives": -1, "tag": None}
        ws = range(args.wait[0], args.wait[1] + 1, max(1, args.wait[2]))
        js = range(args.jump[0], args.jump[1] + 1, max(1, args.jump[2]))
        run_right = _bits("right+B")
        jump_right = _bits("right+jump")
        hit = False
        for w in ws:
            for j in js:
                env.load_state(snap)
                phases = ([(run_right, w)] if w else []) + \
                         [(jump_right, j), (run_right, args.tail)]
                tag = f"w={w},j={j}"
                if _run(env, phases, best, args.target_marker):
                    best["tag"] = tag
                    hit = True
                    break
            if hit:
                break
        print("BEST " + json.dumps(best, ensure_ascii=False), flush=True)
        if args.out and best["tag"]:
            print(f"hint {args.base};{best['tag'].replace(',', ';').replace('=', ':')}",
                  flush=True)
        return 0 if (args.target_marker < 0 or hit) else 1
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
