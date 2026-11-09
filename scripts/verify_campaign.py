#!/usr/bin/env python3
"""不经过内核 sock/共享内存，直接在同一 NESEnv 里验证整条模型链。

    PYTHONPATH=src .venv314/bin/python scripts/verify_campaign.py \\
        --manifest configs/campaigns/supermario_w1.json \\
        --boot-model models/fc_smb_boot_policy.npz

启动、过场、游玩全部按键来自模型。用于在实时入口之前定位“模型本身能否
连续通关”，与 kernel 时序问题分开排查。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.config import load_profile                    # noqa: E402
from fca.decide.local_model import LocalPolicy         # noqa: E402
from fca.route import level_marker_matches             # noqa: E402

X_ADDR = 0x03AD
Y_ADDR = 0x03B8
SCROLL_X_ADDR = 0x071C
SCROLL_PAGE_ADDR = 0x071A
LIVES_ADDR = 0x075A
LEVEL_ADDR = 0x075F


def _state(env) -> tuple[int, int, int, int, int]:
    rv = [int(v) for v in env.ram_values(
        [X_ADDR, Y_ADDR, SCROLL_X_ADDR, SCROLL_PAGE_ADDR, LIVES_ADDR,
         LEVEL_ADDR, LEVEL_ADDR + 1])]
    wx = rv[0] + rv[2] + 256 * rv[3]
    marker = ((rv[5] & 0xFF) << 4) | (rv[6] & 0x0F)
    return rv[0], rv[1], wx, marker, rv[4]


def _manifest(path: str) -> tuple[str, list[dict]]:
    d = json.loads(Path(path).read_text())
    levels = []
    for item in d["levels"]:
        levels.append({
            "id": str(item["id"]),
            "model": str(item["model"]),
            "target_level": int(item["target_level"]),
            "start_marker": int(item.get("start_marker", -1)),
            "start_x": None if item.get("start_x") is None else int(item["start_x"]),
            "start_y": None if item.get("start_y") is None else int(item["start_y"]),
        })
    return str(d["game"]), levels


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="configs/campaigns/supermario_w1.json")
    ap.add_argument("--boot-model", default="models/fc_smb_boot_policy.npz")
    ap.add_argument("--intro-frames", type=int, default=180)
    ap.add_argument("--switch-offset", type=int, default=0,
                    help="模型 Start 后额外零输入帧，模拟实时切换抖动")
    ap.add_argument("--max-level-frames", type=int, default=4000)
    ap.add_argument("--max-wait", type=int, default=1800)
    args = ap.parse_args(argv)
    game, specs = _manifest(args.manifest)
    profile = load_profile(game)
    boot = LocalPolicy(args.boot_model)
    policies = {s["model"]: LocalPolicy(s["model"]) for s in specs}
    from nes_py.nes_env import NESEnv

    env = NESEnv(os.path.expanduser(profile.rom), render_mode="rgb_array")
    results = []
    try:
        env.reset()
        start_at = -1
        f = 0
        prev_bits = 0
        while f < 400:
            ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
            bits = boot.predict(ram, prev_bits)
            if bits and start_at < 0:
                start_at = f
            env.step(bits)
            prev_bits = bits
            f += 1
            if start_at >= 0 and f >= start_at + int(args.intro_frames):
                break
        if start_at < 0:
            print("campaign: 模型 boot 没有 Start", file=sys.stderr)
            return 2
        for _ in range(max(0, int(args.switch_offset))):
            env.step(0)
            f += 1
        x, y, wx, marker, lives0 = _state(env)
        print(f"boot start_at={start_at} switch_f={f} x={x} y={y} "
              f"marker={marker} lives={lives0}", flush=True)
        prev_lives = lives0
        for idx, spec in enumerate(specs):
            if idx > 0:
                waits = 0
                nonzero = 0
                reached = False
                while waits < int(args.max_wait):
                    ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
                    bits = boot.predict(ram, prev_bits)
                    if bits:
                        nonzero += 1
                    env.step(bits)
                    prev_bits = bits
                    waits += 1
                    x, y, wx, marker, lives = _state(env)
                    if lives < prev_lives:
                        print(f"{spec['id']}: LIFE_LOST during wait", flush=True)
                        return 1
                    prev_lives = lives
                    if (marker == spec["start_marker"]
                            and (spec["start_x"] is None or x == spec["start_x"])
                            and (spec["start_y"] is None or y == spec["start_y"])):
                        reached = True
                        break
                print(f"{spec['id']}: wait reached={reached} frames={waits} "
                      f"nonzero={nonzero}", flush=True)
                if not reached:
                    return 1
            policy = policies[spec["model"]]
            level_frames = 0
            max_x = 0
            cleared = False
            prev_bits = 0
            while level_frames < int(args.max_level_frames):
                ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
                bits = policy.predict(ram, prev_bits)
                env.step(bits)
                prev_bits = bits
                level_frames += 1
                x, y, wx, marker, lives = _state(env)
                max_x = max(max_x, wx)
                if lives < prev_lives:
                    print(f"{spec['id']}: LIFE_LOST f={level_frames} wx={wx}",
                          flush=True)
                    return 1
                prev_lives = lives
                if level_marker_matches(marker, spec["target_level"],
                                        spec["start_marker"]):
                    cleared = True
                    break
            results.append({"id": spec["id"], "clear": cleared,
                            "frames": level_frames, "max_x": max_x})
            print(f"{spec['id']}: clear={cleared} frames={level_frames} "
                  f"max_x={max_x}", flush=True)
            if not cleared:
                return 1
        print("RESULT " + json.dumps({"clear": all(r["clear"] for r in results),
                                      "levels": results}, separators=(",", ":")),
              flush=True)
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
