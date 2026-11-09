#!/usr/bin/env python3
"""1-3 升降段小任务：把进入该段前的多个安全状态固化为可复现入口。

对每个入口保存：完整 2 KB RAM、OAM 页、状态 JSON、入口截图、动作前缀；
再用固定探针动作回放，逐帧对照“搜索判死”与“实际掉命”，并把轨迹写成
``probe.json``。入口动作前缀可独立重放，所以不依赖不可序列化的 nes-py
内部快照对象。

    PYTHONPATH=src .venv314/bin/python scripts/lift_task.py \\
        --frontier /tmp/supermario_1-3_frontier.json \\
        --entries 400 420 440 460 470 --out data/eval/lift-task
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

from fca.config import load_profile          # noqa: E402
from fca.kernel.worker import FALL_Y, _death_reason  # noqa: E402
from fca.platform_phase import oam_phase, oam_sprites  # noqa: E402
from fca.replay import apply_boot            # noqa: E402
from fca.route import load_route, save_route, segments_frames, trim_segments  # noqa: E402

X_ADDR = 0x03AD
Y_ADDR = 0x03B8
SCROLL_X_ADDR = 0x071C
SCROLL_PAGE_ADDR = 0x071A
LIVES_ADDR = 0x075A
LEVEL_ADDR = 0x075F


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


def _state(env) -> dict:
    rv = [int(v) for v in env.ram_values(
        [X_ADDR, Y_ADDR, SCROLL_X_ADDR, SCROLL_PAGE_ADDR, LIVES_ADDR,
         LEVEL_ADDR, LEVEL_ADDR + 1])]
    marker = ((rv[5] & 0xFF) << 4) | (rv[6] & 0x0F)
    return {"x": rv[0], "y": rv[1], "scroll": rv[2] + 256 * rv[3],
            "wx": rv[0] + rv[2] + 256 * rv[3], "marker": marker,
            "lives": rv[4]}


def _replay(env, segments) -> None:
    for bits, count in segments:
        for _ in range(int(count)):
            env.step(int(bits) & 0xFF)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--frontier", required=True)
    ap.add_argument("--entries", nargs="+", type=int, default=[400, 420, 440, 460, 470])
    ap.add_argument("--out", default="data/eval/lift-task")
    ap.add_argument("--probe-bits", default="0x82", help="探针动作（默认 right+B）")
    ap.add_argument("--probe-frames", type=int, default=180)
    ap.add_argument("--goal-x", type=int, default=1500)
    args = ap.parse_args(argv)
    profile = load_profile(args.game)
    frontier = load_route(args.frontier)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from nes_py.nes_env import NESEnv

    entries = []
    env = NESEnv(os.path.expanduser(profile.rom), render_mode="rgb_array")
    try:
        for frame in args.entries:
            segs = trim_segments(frontier["segments"], int(frame))
            # 入口本身也必须能独立回放：保存成 route，前缀沿用 frontier 的 prefix。
            route = {
                "game": frontier["game"], "level": frontier["level"],
                "rom_md5": frontier["rom_md5"],
                "boot_frames": frontier["boot_frames"],
                "segments": segs,
                "total_frames": segments_frames(segs),
                "end_x": 0, "level_clear": False,
                "lives_start": frontier["lives_start"],
                "lives_final": frontier["lives_final"],
                "created_at": "2026-11-08T20:40:00+08:00",
            }
            if frontier.get("prefix_segments"):
                route["prefix_segments"] = frontier["prefix_segments"]
                route["prefix_frames"] = frontier.get("prefix_frames")
            for key in ("start_marker", "start_x", "start_y"):
                if key in frontier:
                    route[key] = frontier[key]
            rp = out / f"entry_{frame}.json"
            save_route(rp, route)

            env.reset(); apply_boot(env, profile.boot)
            _replay(env, route.get("prefix_segments") or [])
            _replay(env, route["segments"])
            st = _state(env)
            ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
            np.save(out / f"entry_{frame}_ram.npy", ram)
            np.save(out / f"entry_{frame}_oam.npy", ram[0x200:0x300])
            _write_png(out / f"entry_{frame}.png", np.asarray(env.render()))
            entry = {"frame": int(frame), "route": str(rp), "state": st,
                     "oam_phase": len(oam_phase(ram)),
                     "oam_sprites": len(oam_sprites(ram))}

            # 判死对照：从入口重新回放（保证与保存的 route 相同），逐帧记录。
            env.reset(); apply_boot(env, profile.boot)
            _replay(env, route.get("prefix_segments") or [])
            _replay(env, route["segments"])
            probe = _probe(env, int(args.probe_bits, 0),
                           int(args.probe_frames), st["lives"])
            entry["probe"] = probe
            entry["death_match"] = (
                probe["predicted_frame"] == probe["actual_frame"]
                or (probe["predicted_frame"] >= 0
                    and 0 <= probe["actual_frame"] - probe["predicted_frame"] <= 30)
                or (probe["predicted_frame"] < 0 and probe["actual_frame"] < 0)
            )
            entries.append(entry)
            print(f"entry={frame} state={json.dumps(st)} "
                  f"oam_sprites={entry['oam_sprites']} "
                  f"pred={probe['predicted_frame']} actual={probe['actual_frame']} "
                  f"match={entry['death_match']}", flush=True)
    finally:
        env.close()
    false_positive = [e["frame"] for e in entries
                      if e["probe"]["predicted_frame"] >= 0
                      and e["probe"]["actual_frame"] < 0]
    task = {
        "game": args.game,
        "frontier": args.frontier,
        "entries": entries,
        "death_check": {
            "mode": "y_threshold_vs_actual_life",
            "false_positive_entries": false_positive,
            "note": "predicted=fell/respawn but no life loss within probe; "
                    "moving platforms can carry y past 240 and wrap",
        },
        "goal": {"x": int(args.goal_x), "on_ground_frames": 5,
                 "description": "reach opposite side stable landing, no life loss"},
    }
    (out / "task.json").write_text(json.dumps(task, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    print(f"task saved {out / 'task.json'} entries={len(entries)}")
    return 0


def _probe(env, bits: int, frames: int, lives0: int) -> dict:
    """固定动作回放：记录预测死亡帧（_death_reason）与实际掉命帧。"""
    y_prev = None
    fall = 0
    max_x = 0
    predicted = -1
    actual = -1
    trace = []
    for k in range(1, int(frames) + 1):
        env.step(int(bits) & 0xFF)
        rv = [int(v) for v in env.ram_values(
            [X_ADDR, Y_ADDR, SCROLL_X_ADDR, SCROLL_PAGE_ADDR, LIVES_ADDR])]
        x, y = rv[0], rv[1]
        scroll = rv[2] + 256 * rv[3]
        world = x + scroll
        max_x = max(max_x, world)
        fall = fall + 1 if y >= FALL_Y else 0
        reason = _death_reason(
            x=x, y=y, y_prev=y_prev, world_scroll=scroll, max_x=max_x,
            lives=rv[4], initial_lives=lives0, use_lives=True, fall_streak=fall,
        )
        if reason and predicted < 0:
            predicted = k
        if rv[4] < lives0 and actual < 0:
            actual = k
        if k % 10 == 0 or reason or rv[4] < lives0:
            trace.append({"f": k, "x": x, "y": y, "scroll": scroll,
                          "lives": rv[4], "reason": reason})
        y_prev = y
        if actual >= 0 and k >= actual + 30:
            break
    return {"bits": f"0x{int(bits):02X}", "frames": int(frames),
            "predicted_frame": predicted, "actual_frame": actual,
            "trace": trace}


if __name__ == "__main__":
    raise SystemExit(main())
