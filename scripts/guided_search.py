#!/usr/bin/env python3
"""引导式 beam search：用同 ROM 的 TAS 状态轨迹约束搜索，不按“最远 x”排序。

1-2 的移动平台段正确路径是玩家停在屏幕 x≈112 随平台走；纯 pmax 会追右侧
边缘并掉坑。这里用 TAS 教师（同一 ROM）的 `(world_x, screen_x, y)` 作为
软目标：每个候选状态找 world_x 最近的 TAS 帧，按屏幕位置误差排序；仍然按
真实帧逐段回放并判死/判 marker。

    PYTHONPATH=src .venv314/bin/python scripts/guided_search.py \
      --game supermario_reference --level 1-2 \
      --entry data/routes/reference_1-2_frontier6.json \
      --guide-data data/local_policy/smb_world_tas_teacher_aligned.npz \
      --guide-start 2443 --guide-end 4488 \
      --target-marker 3 --beam 150 --max-seconds 300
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

from fca.config import load_profile          # noqa: E402
from fca.platform_phase import oam_phase      # noqa: E402
from fca.replay import apply_boot            # noqa: E402
from fca.route import load_level_entry, load_route, segments_frames, save_route  # noqa: E402

X_ADDR = 0x03AD
Y_ADDR = 0x03B8
SCROLL_X_ADDR = 0x071C
SCROLL_PAGE_ADDR = 0x071A
LIVES_ADDR = 0x075A
LEVEL_ADDR = 0x075F
STATE_ADDR = 0x001D

DURATIONS = (2, 4, 8, 16, 32)


@dataclass
class Node:
    snap: object
    segs: tuple
    x: int
    y: int
    scroll: int
    wx: int
    lives: int
    marker: int
    pstate: int
    guide: int
    phase: tuple = ()
    last_bits: int = 0


def _state(env):
    rv = [int(v) for v in env.ram_values(
        [X_ADDR, Y_ADDR, SCROLL_X_ADDR, SCROLL_PAGE_ADDR, LIVES_ADDR,
         LEVEL_ADDR, LEVEL_ADDR + 1, STATE_ADDR])]
    scroll = rv[2] + 256 * rv[3]
    return (rv[0], rv[1], scroll, rv[0] + scroll, rv[4],
            ((rv[5] & 0xFF) << 4) | (rv[6] & 0x0F), rv[7])


class Guide:
    def __init__(self, path: str, start: int, end: int) -> None:
        d = np.load(path, allow_pickle=False)
        frame = np.asarray(d["frame"])
        diag = np.asarray(d["diag"])
        self.wx = np.asarray(d["wx"], dtype=np.int32)
        self.x = diag[:, 0].astype(np.int32)
        self.y = diag[:, 1].astype(np.int32)
        sell = (frame >= int(start)) & (frame <= int(end))
        idx = np.flatnonzero(sell)
        if idx.size == 0:
            raise SystemExit("guide 区间没有数据")
        order = np.argsort(self.wx[idx], kind="stable")
        idx = idx[order]
        self.wx = self.wx[idx]
        self.x = self.x[idx]
        self.y = self.y[idx]
        X = np.asarray(d["X"])
        self.phases = [oam_phase(X[i]) for i in idx]

    def score(self, wx: int, x: int, y: int, pstate: int,
              phase: tuple = ()) -> tuple[int, int]:
        i = int(np.searchsorted(self.wx, int(wx)))
        cand = [j for j in (i - 1, i, i + 1) if 0 <= j < len(self.wx)]
        j = min(cand, key=lambda k: abs(int(self.wx[k]) - int(wx)))
        dist = abs(int(y) - int(self.y[j])) + abs(int(x) - int(self.x[j]))
        # 平台相位（OAM sprite 位置/类型）不同，即使玩家 x/y 相同也可能踩在
        # 不同相位的升降平台上；把相位差计入软目标，避免“位置对但平台不对”。
        pd = 0
        if phase:
            pd = len(set(phase) ^ set(self.phases[j]))
        # 接地状态优先，但仍允许跳跃候选；再按世界 x 做很弱的进度 tie-break。
        return (dist + 2 * pd + (0 if pstate == 0 else 6), -int(wx))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--level", required=True)
    ap.add_argument("--entry", required=True, help="起始 route（前缀+分段）")
    ap.add_argument("--guide-data", required=True)
    ap.add_argument("--guide-start", type=int, required=True)
    ap.add_argument("--guide-end", type=int, required=True)
    ap.add_argument("--target-marker", type=int, default=-1)
    ap.add_argument("--beam", type=int, default=150)
    ap.add_argument("--max-seconds", type=float, default=300.0)
    ap.add_argument("--max-expansions", type=int, default=0)
    ap.add_argument("--durations", nargs="+", type=int,
                    default=[2, 4, 8, 16, 32],
                    help="每个宏的帧数档位")
    ap.add_argument("--actions", nargs="+", default=None,
                    help="覆盖动作集合（十六进制）；缺省用关卡配置+基础集合")
    ap.add_argument("--out", default=None)
    ap.add_argument("--best-out", default=None)
    args = ap.parse_args(argv)

    profile = load_profile(args.game)
    spec = load_level_entry(args.game, args.level)
    route = load_route(args.entry)
    guide = Guide(args.guide_data, args.guide_start, args.guide_end)
    if args.actions is not None:
        actions = sorted({int(str(a), 0) & 0xFF for a in args.actions})
    else:
        actions = spec.get("actions") or []
        if isinstance(actions, str):
            actions = [actions]
        actions = {int(str(a), 0) & 0xFF for a in actions}
        # TAS 1-2 的移动平台段主要用 B(0x02)/B+方向；关卡配置里的动作集
        # 不含 0x02，直接照搬会无法复现“站在平台上随平台走”。
        actions.update({0x00, 0x01, 0x02, 0x03, 0x40, 0x41, 0x42, 0x43,
                        0x80, 0x81, 0x82, 0x83, 0x20, 0xA0})
        actions = sorted(actions)
    durations = [int(v) for v in args.durations if int(v) > 0]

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
        x, y, scroll, wx, lives, marker, pstate = _state(env)
        root_phase = oam_phase(
            np.asarray(env.ram_values(range(0x800)), dtype=np.uint8))
        g, _tie = guide.score(wx, x, y, pstate, root_phase)
        root = Node(env.dump_state(), (), x, y, scroll, wx, lives, marker,
                    pstate, g, root_phase, 0)
        print(f"guide: start marker={marker} x={x} y={y} wx={wx} "
              f"guide={g} beam={args.beam}", flush=True)
        beam: list[Node] = [root]
        best = root
        best_guide = root
        expansions = 0
        t0 = time.monotonic()
        while beam and time.monotonic() - t0 < float(args.max_seconds):
            children: dict[tuple, Node] = {}
            for node in beam:
                if time.monotonic() - t0 >= float(args.max_seconds):
                    break
                for bits in actions:
                    for dur in durations:
                        env.load_state(node.snap)
                        ok = True
                        for _ in range(int(dur)):
                            env.step(int(bits))
                            x, y, scroll, wx, lives, marker, pstate = _state(env)
                            if lives < node.lives:
                                ok = False
                                break
                            if (int(args.target_marker) >= 0
                                    and marker == int(args.target_marker)):
                                segs = node.segs + ((int(bits), dur),)
                                print(f"FOUND marker={marker} x={x} y={y} wx={wx} "
                                      f"frames={sum(n for _, n in segs)}", flush=True)
                                if args.out:
                                    full = {
                                        **{k: route[k] for k in (
                                            "game", "level", "rom_md5", "boot_frames",
                                            "lives_start")},
                                        "segments": [[int(b), int(n)] for b, n in
                                                     list(route["segments"]) + list(segs)],
                                        "level_clear": True,
                                        "lives_final": lives,
                                        "created_at": route["created_at"],
                                    }
                                    full["total_frames"] = segments_frames(full["segments"])
                                    full["end_x"] = wx
                                    if "prefix_segments" in route:
                                        full["prefix_segments"] = route["prefix_segments"]
                                        full["prefix_frames"] = route.get("prefix_frames")
                                    for key in ("start_marker", "start_x", "start_y"):
                                        if key in route:
                                            full[key] = route[key]
                                    save_route(args.out, full)
                                return 0
                        if not ok:
                            continue
                        phase = oam_phase(
                            np.asarray(env.ram_values(range(0x800)), dtype=np.uint8))
                        g, _tie = guide.score(wx, x, y, pstate, phase)
                        child = Node(env.dump_state(),
                                     node.segs + ((int(bits), dur),),
                                     x, y, scroll, wx, lives, marker, pstate,
                                     g, phase, int(bits))
                        key = (wx // 8, y // 8, pstate, phase,
                               int(bits) if dur <= 4 else -1, marker)
                        old = children.get(key)
                        if old is None or (child.guide, -child.wx) < (old.guide, -old.wx):
                            children[key] = child
                        if wx > best.wx:
                            best = child
                        if ((child.guide, -child.wx)
                                < (best_guide.guide, -best_guide.wx)):
                            best_guide = child
            expansions += 1
            if not children:
                break
            ranked = sorted(children.values(),
                            key=lambda n: (n.guide, -n.wx, n.marker))
            limit = max(1, int(args.beam))
            # 纯 guide 排序会收敛到平台上的同一个低误差状态，丢掉“起跳后
            # 暂时远离 TAS 轨迹”的分支。保留 55% 引导最优 + 30% 进度最优
            # + 15% 平台相位多样，避免相同玩家状态/不同平台相位的节点被合并。
            n_guide = max(1, int(limit * 0.55))
            keep = ranked[:n_guide]
            kept = {id(n) for n in keep}
            progress = sorted(
                (n for n in children.values() if id(n) not in kept),
                key=lambda n: (-n.wx, n.guide, n.marker))
            n_prog = max(0, int(limit * 0.30))
            add = progress[:n_prog]
            keep.extend(add)
            kept.update(id(n) for n in add)
            if len(keep) < limit:
                seen_phase = set()
                for n in ranked:
                    if id(n) in kept:
                        continue
                    key = hash(n.phase)
                    if key in seen_phase:
                        continue
                    seen_phase.add(key)
                    keep.append(n)
                    if len(keep) >= limit:
                        break
            beam = keep[:limit]
            print(f"layer={expansions} beam={len(beam)} best_wx={best.wx} "
                  f"best_guide={beam[0].guide} elapsed={time.monotonic()-t0:.1f}s",
                  flush=True)
        chosen = best_guide if best_guide.segs else best
        print(f"guided: not found expansions={expansions} best_wx={best.wx} "
              f"best={best.x},{best.y} marker={best.marker} "
              f"guide_wx={chosen.wx} guide={chosen.guide} "
              f"elapsed={time.monotonic()-t0:.1f}s", flush=True)
        if args.best_out and chosen.segs:
            Path(args.best_out).write_text(json.dumps({
                "segments": [[int(b), int(n)] for b, n in chosen.segs],
                "frames": sum(n for _, n in chosen.segs),
                "wx": int(chosen.wx), "x": int(chosen.x), "y": int(chosen.y),
                "guide": int(chosen.guide),
            }, ensure_ascii=False) + "\n", encoding="utf-8")
        return 1
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
