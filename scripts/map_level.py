"""用 solver 的逐帧 hook 建世界 tile 地图（SMB 1-1）。

规则驾驶只能到 ~442；solver 能到 1559，因此地图边界由 solver 决定。
输出 data/level_maps/<game>_<level>.json。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from fca.config import load_profile
from fca.perceive.labels import detect_floor, detect_pipes
from fca.solver import OneLifeSolver


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--frames", type=int, default=1700)
    ap.add_argument("--block-frames", type=int, default=80)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    p = load_profile(args.game)
    ground: dict[int, int] = {}
    pits: dict[int, int] = {}
    pipes: dict[int, int] = {}
    max_x = 0.0

    def hook(pkt, pf) -> None:
        nonlocal max_x
        sx = int(pf.scroll_x)
        for b in detect_floor(pkt.screen, p.ground_y)[0]:
            for col in range(int(b.x), int(b.x2)):
                ground[sx + col] = ground.get(sx + col, 0) + 1
        for b in detect_floor(pkt.screen, p.ground_y)[1]:
            for col in range(int(b.x), int(b.x2)):
                pits[sx + col] = pits.get(sx + col, 0) + 1
        for b in detect_pipes(pkt.screen):
            for col in range(int(b.cx) - 1, int(b.cx) + 2):
                pipes[sx + col] = pipes.get(sx + col, 0) + 1
        if pf.player and pf.player.box:
            max_x = max(max_x, pf.player.box.x + pf.scroll_x)

    solver = OneLifeSolver(
        p, max_frames=args.frames, block_frames=args.block_frames, quiet=True
    )
    stats = solver.run(frame_hook=hook)

    def spans(d: dict[int, int], min_count: int = 2) -> list[list[int]]:
        cols = sorted(c for c, n in d.items() if n >= min_count)
        out: list[list[int]] = []
        for c in cols:
            if out and c <= out[-1][1] + 1:
                out[-1][1] = c
            else:
                out.append([c, c])
        return out

    out = {
        "game": p.name,
        "level": p.level,
        "solver_max_world_x": round(max_x, 1),
        "solver_stats": stats,
        "ground_spans": spans(ground),
        "pit_spans": spans(pits, 2),
        "pipe_spans": spans(pipes, 1),
    }
    path = Path(args.out or f"data/level_maps/{args.game}_{p.level}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
