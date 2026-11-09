#!/usr/bin/env python3
"""把一条 route 回放成横向关卡长图（按滚动量拼接帧）。

    PYTHONPATH=src .venv314/bin/python scripts/render_level_strip.py \\
        --route data/eval/review-2026-11-08-round3/supermario_1-2_frontier.json \\
        --out /tmp/smb_1-2_strip.png --crop-top 32 --every 2

用于离线教师定位“出口管道/房间墙”等静态几何；画面中的敌人是瞬时像素。
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.config import load_profile  # noqa: E402
from fca.replay import apply_boot    # noqa: E402
from fca.route import load_route     # noqa: E402

SCROLL_X_ADDR = 0x071C
SCROLL_PAGE_ADDR = 0x071A


def _write_png(path: Path, rgb) -> None:
    arr = np.ascontiguousarray(rgb)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--route", required=True)
    ap.add_argument("--out", default="/tmp/level_strip.png")
    ap.add_argument("--crop-top", type=int, default=32)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--ruler", type=int, default=0,
                    help=">0 时每 N 世界像素画刻度和坐标")
    args = ap.parse_args(argv)
    profile = load_profile(args.game)
    route = load_route(args.route)
    rom = os.path.expanduser(profile.rom)
    from nes_py.nes_env import NESEnv

    env = NESEnv(rom, render_mode="rgb_array")
    try:
        env.reset()
        apply_boot(env, profile.boot)
        for b, n in route.get("prefix_segments") or []:
            for _ in range(int(n)):
                env.step(int(b) & 0xFF)
        frames: list[tuple[int, np.ndarray]] = []
        n = 0
        for b, count in route["segments"]:
            for _ in range(int(count)):
                env.step(int(b) & 0xFF)
                n += 1
                if n % max(1, int(args.every)) == 0:
                    scroll = int(env.ram_values([SCROLL_X_ADDR])[0]) + 256 * int(
                        env.ram_values([SCROLL_PAGE_ADDR])[0])
                    frames.append((scroll, np.asarray(env.render()).copy()))
        if not frames:
            print("strip: 没有采集到帧", file=sys.stderr)
            return 1
        top = max(0, int(args.crop_top))
        width = max(s + 256 for s, _ in frames)
        canvas = np.zeros((240 - top, width, 3), dtype=np.uint8)
        for scroll, frame in frames:
            canvas[:, scroll:scroll + 256] = frame[top:240, :, :]
        if args.scale > 1:
            canvas = np.repeat(np.repeat(canvas, int(args.scale), axis=0),
                               int(args.scale), axis=1)
        if args.ruler > 0:
            band = 18
            out = np.zeros((canvas.shape[0] + band, canvas.shape[1], 3),
                           dtype=np.uint8)
            out[band:] = canvas
            for wx in range(0, width, int(args.ruler)):
                x = wx * int(args.scale)
                out[0:band, max(0, x - 1):x + 1] = (255, 255, 255)
                if wx % (int(args.ruler) * 2) == 0:
                    import cv2
                    cv2.putText(out, str(wx), (x + 2, band - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                (255, 255, 255), 1, cv2.LINE_AA)
            canvas = out
        _write_png(Path(args.out), canvas)
        print(f"strip: saved {args.out} width={canvas.shape[1]} "
              f"height={canvas.shape[0]} frames={len(frames)} "
              f"max_scroll={width - 256}")
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
