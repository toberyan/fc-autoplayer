#!/usr/bin/env python3
"""从一条（可带 prefix 的）route 末尾状态继续做局部动作探测。

用途：验证“某关末尾到底需要哪个物理按键”。输入 route 的 ``segments`` 会在
``prefix_segments`` 之后回放，然后按 ``--hold`` 给出的动作位图逐帧按住。

    PYTHONPATH=src .venv314/bin/python scripts/probe_route_state.py \\
        --route data/eval/review-2026-11-08-round3/supermario_1-2_frontier.json \\
        --hold down --frames 120

输出每 ``--every`` 帧一行：帧号、x、y、scroll、marker、lives。退出码 0 表示
探测期间命中 ``--target-marker``，1 表示未命中，2 表示输入/ROM/route 错误。
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.act.buttons import bit  # noqa: E402
from fca.config import load_profile  # noqa: E402
from fca.replay import apply_boot, boot_frames  # noqa: E402
from fca.route import load_route, segments_frames  # noqa: E402

X_ADDR = 0x03AD
Y_ADDR = 0x03B8
SCROLL_X_ADDR = 0x071C
SCROLL_PAGE_ADDR = 0x071A
LIVES_ADDR = 0x075A
LEVEL_ADDR = 0x075F


def _marker(l0: int, l1: int) -> int:
    return ((int(l0) & 0xFF) << 4) | (int(l1) & 0x0F)


def _state(env) -> dict:
    rv = [int(v) for v in env.ram_values(
        [X_ADDR, Y_ADDR, SCROLL_X_ADDR, SCROLL_PAGE_ADDR, LIVES_ADDR,
         LEVEL_ADDR, LEVEL_ADDR + 1])]
    return {
        "x": rv[0],
        "y": rv[1],
        "scroll": rv[2] + 256 * rv[3],
        "lives": rv[4],
        "marker": _marker(rv[5], rv[6]),
    }


def _bits(spec: str) -> int:
    if spec.lower().startswith("0x") or spec.isdigit():
        return int(spec, 0) & 0xFF
    out = 0
    for name in spec.replace("+", ",").replace("|", ",").split(","):
        if name.strip():
            out |= bit(name.strip())
    return out


def _write_png(path: Path, rgb) -> None:
    """无第三方依赖的 PNG 写出（仅用于诊断截图）。"""
    arr = rgb
    h, w = int(arr.shape[0]), int(arr.shape[1])
    raw = b"".join(b"\x00" + arr[y].astype("uint8").tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def _replay(env, segments, trace: int = 0, label: str = "") -> int:
    n = 0
    for b, k in segments:
        for _ in range(int(k)):
            env.step(int(b) & 0xFF)
            n += 1
            if trace and n % int(trace) == 0:
                st = _state(env)
                print(f"trace {label} f={n:5d} x={st['x']:4d} y={st['y']:3d} "
                      f"wx={st['x'] + st['scroll']:5d} marker={st['marker']:2d} "
                      f"lives={st['lives']}", flush=True)
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--route", required=True)
    ap.add_argument("--hold", default="down", help="动作名或位图，如 down / down+right / 0x20")
    ap.add_argument("--frames", type=int, default=180)
    ap.add_argument("--script", default=None,
                    help="分阶段动作，如 '0:20;right+jump:24;down:60'")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--target-marker", type=int, default=-1)
    ap.add_argument("--trace-route", type=int, default=0,
                    help="回放 route 时每 N 帧打印世界坐标")
    ap.add_argument("--no-prefix", action="store_true", help="不回放 prefix_segments")
    ap.add_argument("--frame-out", default=None,
                    help="诊断截图前缀：route 结束帧与 hold 后 1/5/15/30/60 帧")
    args = ap.parse_args(argv)

    try:
        profile = load_profile(args.game)
        route = load_route(args.route)
    except Exception as exc:  # noqa: BLE001 - 入口统一报错
        print(f"probe: {exc}", file=sys.stderr)
        return 2
    rom = os.path.expanduser(profile.rom)
    if not Path(rom).is_file():
        print(f"probe: ROM 不存在：{rom}", file=sys.stderr)
        return 2

    from nes_py.nes_env import NESEnv

    env = NESEnv(rom, render_mode="rgb_array")
    try:
        env.reset()
        used = apply_boot(env, profile.boot)
        if used != int(route["boot_frames"]) != boot_frames(profile.boot):
            print(f"probe: boot 帧数不一致 {used} / {route['boot_frames']}", file=sys.stderr)
            return 2
        prefix = route.get("prefix_segments") or []
        if prefix and not args.no_prefix:
            n = _replay(env, prefix)
            print(f"prefix frames={n} state={json.dumps(_state(env), ensure_ascii=False)}",
                  file=sys.stderr, flush=True)
        n = _replay(env, route["segments"], trace=int(args.trace_route), label="route")
        print(f"route frames={n} total={segments_frames(route['segments'])} "
              f"state={json.dumps(_state(env), ensure_ascii=False)}", file=sys.stderr,
              flush=True)
        frames_total = 0
        phases = []
        if args.script:
            for part in args.script.split(";"):
                if not part.strip():
                    continue
                spec, _, count = part.partition(":")
                phases.append((_bits(spec.strip()), int(count)))
        else:
            phases = [(_bits(args.hold), int(args.frames))]
        start_frames = 0
        for bits, count in phases:
            start_frames += count
        print(f"script={[(f'0x{b:02X}', n) for b, n in phases]}", file=sys.stderr,
              flush=True)
        hit = False
        shots = {1, 5, 15, 30, 60}
        if args.frame_out:
            out = Path(args.frame_out)
            _write_png(out.with_name(out.name + "_route.png"), np.asarray(env.render()))
        for bits, count in phases:
            for _ in range(count):
                env.step(bits)
                frames_total += 1
                st = _state(env)
                if args.frame_out and frames_total in shots:
                    out = Path(args.frame_out)
                    _write_png(out.with_name(f"{out.name}_f{frames_total:03d}.png"),
                               np.asarray(env.render()))
                if frames_total % max(1, int(args.every)) == 0 or frames_total == 1:
                    print(f"f={frames_total:5d} bits=0x{bits:02X} x={st['x']:4d} "
                          f"y={st['y']:3d} scroll={st['scroll']:5d} "
                          f"marker={st['marker']:2d} lives={st['lives']}", flush=True)
                if (int(args.target_marker) >= 0
                        and st["marker"] == int(args.target_marker)):
                    print(f"TARGET marker={args.target_marker} at f={frames_total}",
                          flush=True)
                    hit = True
                    break
            if hit:
                break
        print(f"final frames={frames_total} "
              f"state={json.dumps(_state(env), ensure_ascii=False)}", flush=True)
        if args.frame_out:
            out = Path(args.frame_out)
            _write_png(out.with_name(out.name + "_final.png"),
                       np.asarray(env.render()))
        return 0 if (args.target_marker < 0 or hit) else 1
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
