"""开一个真窗口，实时（60fps）播放一条 route，带 HUD —— 用眼睛验收"一命通关"。

    PYTHONPATH=src .venv314/bin/python scripts/watch_route.py [--delay 5] [--max-frames N]

窗口：768x760（256x240 画面 3 倍放大 + 底部 40px 状态条，含帧号 / world X / 生命 / 进度条）。
播完停在最后一帧并显示 LEVEL CLEAR，按 ESC 或关窗退出；结论同时打到 stdout。

open_draw 每帧把新画面 blit_into 同一张 texture —— 直接 `ImageData.set_data` 只改内存缓冲，
sprite 缓存的 texture 不会刷新，表现为"HUD 在动、游戏画面永远停在第一帧"。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path("/home/toberyan/workspace/fc-autoplayer")
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import pyglet  # noqa: E402

from fca.config import load_profile  # noqa: E402
from fca.replay import LEVEL_ADDR, LIVES_ADDR, SCROLL_PAGE_ADDR, SCROLL_X_ADDR, X_ADDR, Y_ADDR, apply_boot  # noqa: E402
from fca.route import level_marker_matches, load_route  # noqa: E402
from nes_py.nes_env import NESEnv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--route", default=str(REPO / "data" / "routes" / "supermario_1-1.json"))
ap.add_argument("--max-frames", type=int, default=0, help="只播前 N 帧（调试用）")
ap.add_argument("--scale", type=int, default=3)
ap.add_argument("--delay", type=float, default=0, help="开演前倒计时秒数（给人留眼睛时间）")
args = ap.parse_args()

prof = load_profile("supermario", REPO / "configs" / "games.toml")
route = load_route(args.route)

env = NESEnv(os.path.expanduser(prof.rom), render_mode="rgb_array")
env.reset()
apply_boot(env, prof.boot)

addrs = [X_ADDR, Y_ADDR, SCROLL_X_ADDR, SCROLL_PAGE_ADDR, LIVES_ADDR, LEVEL_ADDR, LEVEL_ADDR + 1]

# 展平成逐帧 bits
bits_seq: list[int] = []
for b, n in route["segments"]:
    bits_seq.extend([int(b)] * int(n))
total = int(route["total_frames"])
if args.max_frames:
    bits_seq = bits_seq[: args.max_frames]
total = len(bits_seq)

obs0 = env.render()          # boot 后的第一帧，不消耗帧
H, W = obs0.shape[0], obs0.shape[1]
S = args.scale
BAR = 40
WIN_W, WIN_H = W * S, H * S + BAR

win = pyglet.window.Window(WIN_W, WIN_H, caption="FC 1-1 — 一命通关（离线搜索结果回放）")
img = pyglet.image.ImageData(W, H, "RGB", np.ascontiguousarray(obs0[::-1]).tobytes(), pitch=W * 3)
tex = pyglet.image.Texture.create(W, H)
tex.blit_into(img, 0, 0, 0)
sprite = pyglet.sprite.Sprite(tex, x=0, y=BAR)
sprite.scale = S

label = pyglet.text.Label(
    "", font_name="DejaVu Sans", font_size=13, bold=True,
    x=8, y=BAR - 26, color=(235, 235, 235, 255),
)
bar_bg = pyglet.shapes.Rectangle(WIN_W // 2, BAR - 24, WIN_W // 2 - 12, 12, color=(60, 60, 70))
bar_fg = pyglet.shapes.Rectangle(WIN_W // 2, BAR - 24, 0, 12, color=(90, 200, 120))
done_label = pyglet.text.Label(
    "", font_name="DejaVu Sans", font_size=26, bold=True,
    x=WIN_W // 2, y=WIN_H // 2, anchor_x="center", anchor_y="center",
    color=(255, 230, 120, 255),
)

state = {"i": 0, "clear": False, "lives0": None, "max_x": 0, "done": False,
         "delay": float(args.delay)}


@win.event
def on_draw():
    win.clear()
    sprite.draw()
    label.draw()
    bar_bg.draw()
    bar_fg.draw()
    if state["done"] or state["delay"] > 0:
        done_label.draw()


@win.event
def on_key_press(sym, mod):
    if sym == pyglet.window.key.ESCAPE:
        pyglet.app.exit()


def update(dt):
    if state["delay"] > 0:
        state["delay"] = max(0.0, state["delay"] - dt)
        done_label.text = f"START IN {int(state['delay']) + 1}"
        return

    i = state["i"]
    if i >= total:
        if not state["done"]:
            state["done"] = True
            rv = env.ram_values(addrs)
            clear = level_marker_matches((int(rv[5]) << 4) | (int(rv[6]) & 0x0F), 1, 0)
            lv = int(rv[4])
            done_label.text = "LEVEL CLEAR" if clear else "NO CLEAR"
            print(f"LIVE_DONE frames={total} clear={clear} lives={lv} max_x={state['max_x']}", flush=True)
        return

    obs, _r, _t0, _t1, _i = env.step(bits_seq[i])
    rv = env.ram_values(addrs)
    x = int(rv[0])
    world = x + int(rv[2]) + 256 * int(rv[3])
    lv = int(rv[4])
    if state["lives0"] is None:
        state["lives0"] = lv
    state["max_x"] = max(state["max_x"], world)
    img.set_data("RGB", W * 3, np.ascontiguousarray(obs[::-1].astype("uint8")).tobytes())
    tex.blit_into(img, 0, 0, 0)
    label.text = f"FRAME {i+1:04d}/{total}   X={world:4d}   LIVES {lv}"
    p = min(1.0, world / 3267.0)
    bar_fg.width = int((WIN_W // 2 - 12) * p)
    state["i"] += 1


pyglet.clock.schedule_interval(update, 1 / 60.0)
pyglet.app.run()
env.close()
