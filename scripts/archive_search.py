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
from fca.platform_phase import (  # noqa: E402
    PLAYER_STATE_ADDR, oam_phase, screen_phase, support_id,
)
from fca.replay import apply_boot          # noqa: E402
from fca.route import load_route           # noqa: E402

X_ADDR = 0x03AD
Y_ADDR = 0x03B8
SCROLL_X_ADDR = 0x071C
SCROLL_PAGE_ADDR = 0x071A
LIVES_ADDR = 0x075A
LEVEL_ADDR = 0x075F

ACTIONS = (0x00, 0x80, 0x82, 0x81, 0x83, 0x01, 0x03, 0x40, 0x41, 0x42, 0x43, 0x20, 0xA0)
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
         LEVEL_ADDR, LEVEL_ADDR + 1, PLAYER_STATE_ADDR])]
    scroll = rv[2] + 256 * rv[3]
    marker = ((rv[5] & 0xFF) << 4) | (rv[6] & 0x0F)
    # rv[7] = SMB $001D：0=接地，1/2/3=跳跃/下落。支撑判定用它做主判据，
    # 像素只用来识别平台颜色/位置，避免马里奥自己的橙色像素造成假支撑。
    return rv[0], rv[1], scroll, rv[0] + scroll, rv[4], marker, rv[7]


def _phase(env, ram) -> tuple:
    return (oam_phase(ram), screen_phase(np.asarray(env.render())))


def _verify_support(env, snap, frames: int, *, strict: bool = False):
    """落地后 0 输入保持：生命不降且**连续接地同一个平台**才算可接续支撑。

    只看累计命中会让“空中 12 帧里 10 帧碰到自己的橙色像素”通过认证。这里用
    ``$001D==0`` 作为接地判据，并要求末帧仍接地、末段连续接地至少
    ``min(5, frames)`` 帧；``strict=True`` 时要求最长连续段 >= frames-2，
    用于把瞬态移动平台落脚和“已稳定接通”区分开。

    移动平台会把玩家短暂带离地面（平台下降比玩家快），因此不能要求整个
    保持期都接地；但也不能回到旧的“任意 7/12 帧命中”口径。返回的
    ``max_streak`` 供调用方判断是否达到 strict 稳定标准。
    """
    env.load_state(snap)
    x, y, scroll, wx, lives, marker, pstate = _state(env)
    lives0 = lives
    max_streak = 0
    streak = 0
    last_color = None
    for _ in range(int(frames)):
        env.step(0)
        x, y, scroll, wx, lives, marker, pstate = _state(env)
        if lives < lives0:
            return False, None
        if pstate != 0:
            streak = 0
            last_color = None
            continue
        sid = support_id(np.asarray(env.render()), x, y, wx, grounded=True)
        color = sid[0]
        if color in ("grounded", "none") and last_color not in (
                None, "grounded", "none"):
            color = last_color
        same = (last_color is None or color == last_color
                or color in ("grounded", "none")
                or last_color in ("grounded", "none"))
        streak = streak + 1 if same else 1
        last_color = color
        max_streak = max(max_streak, streak)
    min_streak = max(1, int(frames) - 2) if strict else min(5, int(frames))
    if pstate != 0 or streak < min_streak:
        return False, None
    ram = np.asarray(env.ram_values(range(0x800)), dtype=np.uint8)
    ph = _phase(env, ram)
    sid = support_id(np.asarray(env.render()), x, y, wx, grounded=True)
    if sid[0] in ("grounded", "none") and last_color is not None:
        sid = (last_color, sid[1], sid[2])
    return True, (env.dump_state(), x, y, scroll, wx, lives, ph, sid,
                  max_streak, streak)


def _key(n: Node) -> tuple:
    vy_sign = 1 if n.vy > 0 else (-1 if n.vy < 0 else 0)
    return (n.phase, n.wx // 16, n.y // 12, n.vx // 2, vy_sign,
            min(n.support, 9) // 3, n.last_bits)


def _diverse_split(nodes: list[Node], limit: int) -> tuple[list[Node], list[Node]]:
    """保留“最远 x”与“相位不同”的两类节点，返回 (keep, dropped)。

    只按 (scroll, wx) 排序会把“先向左退、等移动平台、再向上接平台”的分支
    永久挤掉。这里一半按进度保留，另一半按 OAM/画面相位、支撑段和最后动作
    去重保留；被挤出的节点进 reservoir，之后仍可被重新取出。
    """
    limit = max(1, int(limit))
    if len(nodes) <= limit:
        return list(nodes), []
    ordered = sorted(nodes, key=lambda n: (n.scroll, n.wx), reverse=True)
    half = max(1, limit // 2)
    keep = ordered[:half]
    rest = ordered[half:]
    seen: set[tuple] = set()
    diverse: list[Node] = []
    for n in rest:
        key = (hash(n.phase), n.wx // 32, min(n.support, 9) // 3, n.last_bits)
        if key in seen:
            continue
        seen.add(key)
        diverse.append(n)
        if len(keep) + len(diverse) >= limit:
            break
    if len(keep) + len(diverse) < limit:
        chosen = {id(n) for n in keep + diverse}
        for n in rest:
            if id(n) in chosen:
                continue
            diverse.append(n)
            if len(keep) + len(diverse) >= limit:
                break
    keep = keep + diverse[: max(0, limit - len(keep))]
    kept = {id(n) for n in keep}
    dropped = [n for n in nodes if id(n) not in kept]
    return keep, dropped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--entry", required=True)
    ap.add_argument("--goal-x", type=int, default=1700)
    ap.add_argument("--goal-support", action="store_true",
                    help="以到达新支撑面为目标（允许向左/向上），忽略 goal_x")
    ap.add_argument("--target-marker", type=int, default=-1,
                    help="命中该 marker 即成功（1-2 出口用）")
    ap.add_argument("--hold-frames", type=int, default=45,
                    help="候选落地后 0 输入持续支撑认证帧数")
    ap.add_argument("--allow-unstable-entry", action="store_true",
                    help="允许入口未通过 hold 认证，仅作为探索锚点")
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
        x, y, scroll, wx, lives, marker, pstate = _state(env)
        ram = np.asarray(env.ram_values(range(0x800)), dtype=np.uint8)
        root_ok, post = _verify_support(env, env.dump_state(),
                                        int(args.hold_frames))
        if not root_ok:
            if not args.allow_unstable_entry:
                print("archive: entry not certified by hold", file=sys.stderr)
                return 2
            print("archive: unstable entry allowed", file=sys.stderr)
            snap2 = env.dump_state()
            x, y, scroll, wx, lives, marker, pstate = _state(env)
            ph = _phase(env, np.asarray(env.ram_values(range(0x800)), dtype=np.uint8))
            root_support = support_id(np.asarray(env.render()), x, y, wx,
                                      grounded=(pstate == 0))
            sup = 0
        else:
            (snap2, x, y, scroll, wx, lives, ph, root_support, sup,
             _root_last) = post
        root_stable = sup >= max(1, int(args.hold_frames) - 2)
        root = Node(snap2, ((0, int(args.hold_frames)),), x, y, scroll, wx,
                    lives, ph, support=sup, support_key=root_support,
                    vx=0, vy=0, last_bits=0)
        seen_support = {root_support}
        best_support = None
        archive: dict[tuple, Node] = {_key(root): root}
        queue: list[Node] = [root]
        reservoir: list[Node] = []
        best = root
        best_landing = root if root_stable else None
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
                    last_color = (node.support_key[0]
                                  if node.support >= 1 else None)
                    sid = (node.support_key if node.support >= 1
                           else ("none", -1, -1))
                    vy = 0
                    vx = 0
                    hit_marker = False
                    for kf in range(int(dur)):
                        env.step(int(bits) & 0xFF)
                        x, y, scroll, wx, lives, marker, pstate = _state(env)
                        if lives < node.lives:
                            ok = False
                            break
                        vy = y - prev_y
                        vx = wx - prev_wx
                        # 每帧都读 $001D 接地状态，所以 support 不会因“未抽查”
                        # 被清零；像素身份只需每 8 帧/首帧/末帧刷新一次。
                        if pstate == 0:
                            refresh = (last_color is None or kf % 8 == 0
                                       or kf == int(dur) - 1)
                            if refresh:
                                frame_now = np.asarray(env.render())
                                sid = support_id(frame_now, x, y, wx, grounded=True)
                                color = sid[0]
                                if color in ("grounded", "none") and last_color not in (
                                        None, "grounded", "none"):
                                    color = last_color
                                same = (last_color is None or color == last_color
                                        or color in ("grounded", "none")
                                        or last_color in ("grounded", "none"))
                                support = support + 1 if same else 1
                                last_color = color
                            else:
                                support += 1
                        else:
                            support = 0
                            last_color = None
                            sid = ("none", -1, -1)
                        prev_y = y
                        prev_wx = wx
                        if (int(args.target_marker) >= 0
                                and marker == int(args.target_marker)
                                and lives >= node.lives):
                            hit_marker = True
                            break
                    expansions += 1
                    if not ok:
                        continue
                    if hit_marker:
                        segs = node.segs + ((int(bits), kf + 1),)
                        print(f"FOUND marker={marker} x={x} y={y} wx={wx} "
                              f"frames={sum(n for _, n in segs)}", flush=True)
                        if args.out:
                            Path(args.out).write_text(json.dumps({
                                "segments": segs,
                                "frames": sum(n for _, n in segs),
                                "target_marker": int(args.target_marker),
                            }, ensure_ascii=False) + "\n", encoding="utf-8")
                        return 0
                    ram = np.asarray(env.ram_values(range(0x800)), dtype=np.uint8)
                    ph = _phase(env, ram)
                    child = Node(env.dump_state(),
                                 node.segs + ((int(bits), int(dur)),),
                                 x, y, scroll, wx, lives, ph,
                                 vx=vx, vy=vy, support=support,
                                 support_key=sid,
                                 last_bits=int(bits) & 0xFF)
                    stable_support = False
                    if support >= 5:
                        ok_hold, post = _verify_support(
                            env, child.snap, int(args.hold_frames))
                        if ok_hold:
                            (snap2, x, y, scroll, wx, lives, ph, sid, sup,
                             _last_streak) = post
                            support = sup
                            stable_support = (
                                sup >= max(1, int(args.hold_frames) - 2))
                            child = Node(snap2,
                                         child.segs + ((0, int(args.hold_frames)),),
                                         x, y, scroll, wx, lives, ph,
                                         vx=0, vy=0, support=support,
                                         support_key=sid, last_bits=0)
                    if stable_support and (best_landing is None
                                           or wx > best_landing.wx):
                        best_landing = child
                    new_support = (stable_support
                                   and sid not in seen_support
                                   and abs(wx - root.wx) >= 20)
                    if new_support:
                        seen_support.add(sid)
                        if best_support is None:
                            best_support = child
                    if int(args.target_marker) >= 0:
                        goal_hit = False
                    elif args.goal_support:
                        goal_hit = new_support
                    else:
                        goal_hit = stable_support and wx >= int(args.goal_x)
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
            # 保留相位多样分支：否则“向左退/等平台”会被最远 x 分支挤掉。
            if len(queue) > int(args.frontier):
                queue, dropped = _diverse_split(queue, int(args.frontier))
                reservoir.extend(dropped)
            if not queue and reservoir:
                queue, reservoir = _diverse_split(reservoir, int(args.frontier))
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
