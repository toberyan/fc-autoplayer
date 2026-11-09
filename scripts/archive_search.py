#!/usr/bin/env python3
"""最小状态档案 v2：保留平台相位/速度/支撑帧，并重新采样旧档案。

    PYTHONPATH=src .venv314/bin/python scripts/archive_search.py \\
        --entry data/routes/supermario_1-3_lift_1339.json \\
        --goal-x 1700 --max-seconds 300

与 v1 的区别：
  * 节点携带 vx/vy/support_frames/last_bits，支撑帧跨宏累积；
  * 键用 world x、速度相位、支撑帧，而不是屏幕 x；
  * 队列超限后旧节点进入 reservoir，之后会被重新取出，不再永久丢弃；
  * 宏长度覆盖 1..120 的更多档位，接触候选在短宏中保留。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.config import load_profile        # noqa: E402
from fca.platform_phase import foot_support, oam_phase, screen_phase, support_id  # noqa: E402
from fca.replay import apply_boot          # noqa: E402
from fca.route import load_route           # noqa: E402

X_ADDR = 0x03AD
Y_ADDR = 0x03B8
SCROLL_X_ADDR = 0x071C
SCROLL_PAGE_ADDR = 0x071A
LIVES_ADDR = 0x075A
LEVEL_ADDR = 0x075F

ACTIONS = (0x00, 0x80, 0x82, 0x81, 0x83, 0x40, 0x41, 0x42, 0x43, 0x20, 0xA0)
DURATIONS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 90, 120)


@dataclass
class Node:
    snap: object
    segs: tuple
    x: int
    y: int
    scroll: int
    wx: int
    lives: int
    phase: tuple
    vx: int = 0
    vy: int = 0
    support: int = 0
    support_key: tuple = ("none", -1, -1)
    last_bits: int = 0


def _state(env):
    rv = [int(v) for v in env.ram_values(
        [X_ADDR, Y_ADDR, SCROLL_X_ADDR, SCROLL_PAGE_ADDR, LIVES_ADDR,
         LEVEL_ADDR, LEVEL_ADDR + 1])]
    scroll = rv[2] + 256 * rv[3]
    marker = ((rv[5] & 0xFF) << 4) | (rv[6] & 0x0F)
    return rv[0], rv[1], scroll, rv[0] + scroll, rv[4], marker


def _phase(env, ram) -> tuple:
    return (oam_phase(ram), screen_phase(np.asarray(env.render())))


def _key(n: Node) -> tuple:
    vy_sign = 1 if n.vy > 0 else (-1 if n.vy < 0 else 0)
    return (n.phase, n.wx // 16, n.y // 12, n.vx // 2, vy_sign,
            min(n.support, 9) // 3, n.last_bits)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--entry", required=True)
    ap.add_argument("--goal-x", type=int, default=1700)
    ap.add_argument("--goal-support", action="store_true",
                    help="以到达新支撑面为目标（允许向左/向上），忽略 goal_x")
    ap.add_argument("--max-seconds", type=float, default=300.0)
    ap.add_argument("--max-nodes", type=int, default=5000)
    ap.add_argument("--frontier", type=int, default=200)
    ap.add_argument("--out", default=None)
    ap.add_argument("--best-out", default=None)
    ap.add_argument("--route-out", default=None)
    args = ap.parse_args(argv)
    profile = load_profile(args.game)
    route = load_route(args.entry)
    from nes_py.nes_env import NESEnv

    env = NESEnv(os.path.expanduser(profile.rom), render_mode="rgb_array")
    try:
        env.reset(); apply_boot(env, profile.boot)
        for bits, count in route.get("prefix_segments") or []:
            for _ in range(int(count)):
                env.step(int(bits) & 0xFF)
        for bits, count in route["segments"]:
            for _ in range(int(count)):
                env.step(int(bits) & 0xFF)
        x, y, scroll, wx, lives, marker = _state(env)
        ram = np.asarray(env.ram_values(range(0x800)), dtype=np.uint8)
        root_support = support_id(np.asarray(env.render()), x, y, wx)
        root = Node(env.dump_state(), (), x, y, scroll, wx, lives,
                    _phase(env, ram), support_key=root_support)
        seen_support = {root_support}
        best_support = None
        archive: dict[tuple, Node] = {_key(root): root}
        queue: list[Node] = [root]
        reservoir: list[Node] = []
        best = root
        best_landing = None
        t0 = time.monotonic()
        expansions = 0
        while queue and len(archive) < int(args.max_nodes):
            if time.monotonic() - t0 > float(args.max_seconds):
                print("archive: deadline", flush=True)
                break
            node = queue.pop(0)
            if node.wx > best.wx:
                best = node
            for bits in ACTIONS:
                for dur in DURATIONS:
                    if time.monotonic() - t0 > float(args.max_seconds):
                        break
                    env.load_state(node.snap)
                    ok = True
                    prev_y = node.y
                    prev_wx = node.wx
                    support = node.support
                    vy = 0
                    vx = 0
                    for kf in range(int(dur)):
                        env.step(int(bits) & 0xFF)
                        x, y, scroll, wx, lives, marker = _state(env)
                        if lives < node.lives:
                            ok = False
                            break
                        vy = y - prev_y
                        vx = wx - prev_wx
                        sid = ("none", -1, -1)
                        if dur <= 16 or kf % 4 == 0:
                            frame_now = np.asarray(env.render())
                            on_support = foot_support(frame_now, x, y)
                            if on_support:
                                sid = support_id(frame_now, x, y, wx)
                        else:
                            on_support = False
                        support = support + 1 if on_support else 0
                        prev_y = y
                        prev_wx = wx
                    expansions += 1
                    if not ok:
                        continue
                    ram = np.asarray(env.ram_values(range(0x800)), dtype=np.uint8)
                    ph = _phase(env, ram)
                    child = Node(env.dump_state(),
                                 node.segs + ((int(bits), int(dur)),),
                                 x, y, scroll, wx, lives, ph,
                                 vx=vx, vy=vy, support=support,
                                 support_key=sid,
                                 last_bits=int(bits) & 0xFF)
                    if support >= 5 and (best_landing is None
                                         or wx > best_landing.wx):
                        best_landing = child
                    new_support = (support >= 5
                                   and sid not in seen_support
                                   and abs(wx - root.wx) >= 20)
                    if new_support:
                        seen_support.add(sid)
                        if best_support is None:
                            best_support = child
                    goal_hit = (new_support if args.goal_support
                                else (wx >= int(args.goal_x) and support >= 5))
                    if goal_hit:
                        segs = child.segs
                        print(f"FOUND wx={wx} x={x} y={y} scroll={scroll} "
                              f"support={support} sid={sid} "
                              f"frames={sum(n for _, n in segs)}", flush=True)
                        if args.out:
                            Path(args.out).write_text(json.dumps({
                                "segments": segs,
                                "frames": sum(n for _, n in segs),
                                "goal_x": int(args.goal_x),
                            }, ensure_ascii=False) + "\n", encoding="utf-8")
                        return 0
                    k = _key(child)
                    if k in archive:
                        continue
                    archive[k] = child
                    queue.append(child)
            # 队列只是本轮工作集；溢出的节点进入 reservoir，之后重新采样。
            if len(queue) > int(args.frontier):
                queue.sort(key=lambda n: (n.scroll, n.wx), reverse=True)
                reservoir.extend(queue[int(args.frontier):])
                queue = queue[: int(args.frontier)]
            if not queue and reservoir:
                reservoir.sort(key=lambda n: (n.scroll, n.wx), reverse=True)
                queue = reservoir[: int(args.frontier)]
                reservoir = reservoir[int(args.frontier):]
            elif reservoir and len(queue) < int(args.frontier) // 4:
                queue.append(reservoir.pop(0))
            if len(archive) % 200 == 0:
                print(f"archive={len(archive)} queue={len(queue)} "
                      f"reservoir={len(reservoir)} best_wx={best.wx} "
                      f"best_scroll={best.scroll} exp={expansions} "
                      f"elapsed={time.monotonic() - t0:.1f}s", flush=True)
        print(f"archive: not found archive={len(archive)} "
              f"reservoir={len(reservoir)} best_wx={best.wx} "
              f"best_scroll={best.scroll} exp={expansions} "
              f"best_landing_wx={best_landing.wx if best_landing else -1} "
              f"best_support_wx={best_support.wx if best_support else -1} "
              f"elapsed={time.monotonic() - t0:.1f}s", flush=True)
        chosen = best_support or best_landing or best
        if chosen.segs:
            record = {"segments": [list(s) for s in chosen.segs],
                      "frames": sum(n for _, n in chosen.segs),
                      "wx": int(chosen.wx), "scroll": int(chosen.scroll),
                      "support": int(chosen.support),
                      "stable": best_landing is not None}
            if args.best_out:
                Path(args.best_out).write_text(
                    json.dumps(record, ensure_ascii=False) + "\n",
                    encoding="utf-8")
            if args.route_out:
                from fca.route import save_route, segments_frames
                segs = [[int(b), int(n)] for b, n in route["segments"]] + \
                       [[int(b), int(n)] for b, n in chosen.segs]
                out = dict(route)
                out["segments"] = segs
                out["total_frames"] = segments_frames(segs)
                out["end_x"] = int(chosen.wx)
                out["level_clear"] = False
                save_route(args.route_out, out)
                print(f"archive: best route saved {args.route_out} "
                      f"frames={out['total_frames']}", flush=True)
        return 1
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
