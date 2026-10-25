"""把 FCEUX FM2 输入逐帧回放进 nes-py 内核，验证是否一命过 1-1。

FM2 按钮顺序：R L D U T S B A（T=start, S=select）。
不跑 run_boot：1-1 的 TAS 从开机/标题开始，boot 由输入本身完成。
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from fca.act.buttons import Button, pack
from fca.config import load_profile
from fca.kernel.client import KernelClient
from fca.perceive.oam import OamPerception

_FM2_BITS = {
    "R": Button.RIGHT,
    "L": Button.LEFT,
    "D": Button.DOWN,
    "U": Button.UP,
    "T": Button.START,
    "S": Button.SELECT,
    "B": Button.B,
    "A": Button.A,
}


def parse_fm2(path: str | Path) -> list[int]:
    out: list[int] = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("|"):
            continue
        parts = line.split("|")
        if len(parts) < 3:
            continue
        buttons = parts[2]
        bits = 0
        for i, ch in enumerate(buttons[:8]):
            if ch != "." and ch in _FM2_BITS:
                bits |= int(_FM2_BITS[ch])
        out.append(bits)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--fm2", required=True)
    ap.add_argument("--every", type=int, default=5)
    args = ap.parse_args(argv)

    profile = load_profile(args.game)
    inputs = parse_fm2(args.fm2)
    if not inputs:
        raise SystemExit("FM2 没有输入行")
    print(f"tas_frames={len(inputs)}", flush=True)

    scroll = (
        (profile.scroll_x_addr, profile.scroll_page_addr)
        if profile.scroll_x_addr >= 0 and profile.scroll_page_addr >= 0 else None
    )
    percep = OamPerception(
        ground_y=profile.ground_y,
        player_start=profile.player_start,
        player_min_height=profile.player_min_height,
        player_ram_addr=(profile.player_x_addr, profile.player_y_addr),
        player_size=(profile.player_w, profile.player_h),
        scroll_addr=scroll,
    )

    k = KernelClient(profile.rom, realtime=True, max_frames=0)
    lives0 = -1
    max_x = 0.0
    try:
        for i, bits in enumerate(inputs):
            k.send(bits, ttl=1, macro="tas")
            if i % max(1, args.every) != 0:
                continue
            pkt = k.wait_frames(1, timeout=3.0)
            pf = percep.update(pkt.ram, pkt.screen, pkt.frame_id)
            lives = int(pkt.ram[profile.lives_addr]) if profile.lives_addr >= 0 else -1
            if lives0 < 0:
                lives0 = lives
            wx = (pf.player.box.x + pf.scroll_x) if pf.player and pf.player.box else -1
            max_x = max(max_x, wx)
            if i % 120 == 0:
                print(f"tas={i} frame={pkt.frame_id} wx={wx:.0f} max={max_x:.0f} lives={lives}",
                      flush=True)
            if lives0 >= 0 and lives < lives0:
                print(f"FAIL life {lives0}->{lives} at tas={i} wx={wx:.0f}", flush=True)
                return 1
            if profile.goal_x and wx >= profile.goal_x:
                print(f"CLEAR tas={i} wx={wx:.0f} max={max_x:.0f} lives={lives}", flush=True)
                return 0
        print(f"END tas={len(inputs)} max={max_x:.0f} lives0={lives0}", flush=True)
        return 0
    finally:
        k.close()


if __name__ == "__main__":
    raise SystemExit(main())
