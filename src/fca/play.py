"""最小可运行闭环：内核 → OAM 感知 → 规则快环 → 按键。

用法：
    PYTHONPATH=src .venv/bin/python -m fca.play --game supermario --frames 600

这不是完整双环；Laya 慢环还没接。但它已经是真实 60 Hz 内核 + 30 Hz 规则
快环，能验证启动、感知、决策、按键整条链路。
"""
from __future__ import annotations

import argparse
import time

from fca.config import load_profile
from fca.decide.rules import RuleController
from fca.kernel.client import KernelClient, run_boot
from fca.perceive.oam import OamPerception


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--frames", type=int, default=600, help="boot 后跑多少模拟帧")
    ap.add_argument("--fps", type=int, default=30, help="快环频率")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    profile = load_profile(args.game)
    ram_anchor = (
        (profile.player_x_addr, profile.player_y_addr)
        if profile.player_x_addr >= 0 and profile.player_y_addr >= 0 else None
    )
    percep = OamPerception(
        ground_y=profile.ground_y,
        player_start=profile.player_start,
        player_min_height=profile.player_min_height,
        player_ram_addr=ram_anchor,
        player_size=(profile.player_w, profile.player_h),
    )
    controller = RuleController(use_wall_jump=profile.wall_jump)

    t0 = time.time()
    with KernelClient(profile.rom, realtime=True, max_frames=0) as k:
        run_boot(k, profile)
        start_frame = k.latest_frame().frame_id
        if not args.quiet:
            print(f"boot done frame={start_frame} in {time.time() - t0:.2f}s; "
                  f"fast loop {args.fps} Hz")

        processed = 0
        next_tick = time.perf_counter()
        last_report = -1
        while processed < args.frames:
            try:
                pkt = k.latest_frame(timeout=0.5)
            except TimeoutError:
                break
            pf = percep.update(pkt.ram, pkt.screen, pkt.frame_id)
            decision = controller.step(pf)
            k.send(decision.command.bits, ttl=decision.command.ttl, macro=decision.reason)
            processed += 1

            if not args.quiet and pkt.frame_id - last_report >= 30:
                last_report = pkt.frame_id
                p = pf.player
                print(
                    f"frame={pkt.frame_id:4d} x={p.box.x if p and p.box else -1:5.1f} "
                    f"ground={pf.ground_ahead_t} pit={pf.pit_ahead_t} "
                    f"wall={pf.wall_ahead_t} stuck={controller.stuck:2d} "
                    f"action={decision.reason}"
                )

            next_tick += 1.0 / max(1, args.fps)
            now = time.perf_counter()
            if next_tick > now:
                time.sleep(next_tick - now)
            else:
                next_tick = now

        stats = k.stats
        print(f"done frames={processed} elapsed={time.time() - t0:.2f}s stats={stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
