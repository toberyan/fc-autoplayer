#!/usr/bin/env python3
"""独立帧查看器：attach 内核共享内存，60 Hz 显示画面 + RAM HUD。

    .venv/bin/python scripts/frame_viewer.py --shm fca_123_abcd --scale 3

由 ``scripts/play_local.py --render`` 自动拉起。与控制进程分离，渲染掉帧
不会拖慢 60 Hz 的决策/按键循环。
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.kernel.protocol import (  # noqa: E402
    FRAME_C, FRAME_H, FRAME_W, frame_view, ram_view, read_header,
)


def _parse(argv):
    ap = argparse.ArgumentParser(prog="frame_viewer.py")
    ap.add_argument("--shm", required=True)
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--max-seconds", type=float, default=0.0)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = _parse(argv)
    import pyglet

    try:
        shm = shared_memory.SharedMemory(name=args.shm, track=False)
    except TypeError:                     # Python 3.12 没有 track 参数
        shm = shared_memory.SharedMemory(name=args.shm)
    buf = shm.buf
    scale = max(1, int(args.scale))
    bar = 28
    win = pyglet.window.Window(FRAME_W * scale, FRAME_H * scale + bar,
                               caption="FC 1-1 — 本地模型实时操作")
    img = pyglet.image.ImageData(FRAME_W, FRAME_H, "RGB",
                                 bytes(FRAME_W * FRAME_H * FRAME_C), pitch=FRAME_W * 3)
    tex = pyglet.image.Texture.create(FRAME_W, FRAME_H)
    tex.blit_into(img, 0, 0, 0)
    sprite = pyglet.sprite.Sprite(tex, x=0, y=bar)
    sprite.scale = scale
    label = pyglet.text.Label("waiting for frames...", font_size=12, x=8, y=8)
    state = {"last": -1, "t0": time.time()}

    @win.event
    def on_draw():
        win.clear()
        sprite.draw()
        label.draw()

    def tick(dt):
        seq1, frame_id, _episode, _done, index = read_header(buf)
        if seq1 & 1:
            return
        if frame_id == state["last"]:
            return
        frame = np.array(frame_view(buf, index))          # copy
        ram = np.array(ram_view(buf))                      # copy
        seq2 = read_header(buf)[0]
        if seq1 != seq2:
            return
        state["last"] = frame_id
        img = pyglet.image.ImageData(
            FRAME_W, FRAME_H, "RGB",
            np.ascontiguousarray(frame[::-1]).tobytes(), pitch=FRAME_W * 3,
        )
        tex.blit_into(img, 0, 0, 0)
        wx = int(ram[0x03AD]) + int(ram[0x071C]) + 256 * int(ram[0x071A])
        level = ((int(ram[0x075F]) & 0xFF) << 4) | (int(ram[0x0760]) & 0x0F)
        tail = "  CLEAR" if level == 1 else ""
        label.text = (f"frame={frame_id} wx={wx} lives={ram[0x075A]} "
                      f"level={level}{tail}")
        if args.max_seconds and time.time() - state["t0"] > args.max_seconds:
            pyglet.app.exit()

    pyglet.clock.schedule_interval(tick, 1 / 60.0)
    pyglet.app.run()
    win.close()
    shm.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
