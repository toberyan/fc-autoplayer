#!/usr/bin/env python3
"""审计扰动增广标签：偏离态之后继续回放原路线，是否还能清关？

``augment_policy_data.py`` 在偏离态上直接使用 ``actions[t+k]`` 作为标签。
本脚本回答一个更基本的问题：从该偏离态开始，**原路线后缀**是否仍然有效？
无效的样本就是“标签不是纠错动作”的直接证据；有效样本说明该扰动没有破坏
原路线的可达性。

    PYTHONPATH=src .venv314/bin/python scripts/audit_policy_labels.py \\
        --route data/routes/supermario_1-1.json \\
        --suite data/local_policy/smb_1-1_fail7.json

输出每个 case 的 ``(frame, bits, k, clear, death_frame, max_wx)`` 与汇总
valid/total + Wilson 95% 区间。退出码 0 = 所有旧标签都仍能清关；1 = 有无效标签。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.config import load_profile          # noqa: E402
from fca.replay import apply_boot            # noqa: E402
from fca.route import load_level_entry, load_route  # noqa: E402


def _parse(argv):
    ap = argparse.ArgumentParser(prog="audit_policy_labels.py")
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--level", default="1-1")
    ap.add_argument("--route", default="data/routes/supermario_1-1.json")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--max-wait", type=int, default=1800)
    ap.add_argument("--rom", default=None)
    return ap.parse_args(argv)


def _load_cases(path: str):
    data = json.loads(Path(path).expanduser().read_text())
    out = []
    for item in data:
        if isinstance(item, dict):
            frame, k, bits = item["frame"], item["frames"], item["bits"]
        else:
            frame, k, bits = item
        bits = int(bits, 0) if isinstance(bits, str) else int(bits)
        out.append((int(frame), max(1, int(k)), int(bits) & 0xFF))
    return out


def _flatten(route) -> list[int]:
    return [int(b) for b, n in route["segments"] for _ in range(int(n))]


def _wilson(ok: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = ok / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _run_case(env, profile, actions, prefix, case, target_level):
    frame, k, bits = case
    env.reset()
    apply_boot(env, profile.boot)
    if prefix is not None:
        for b, n in prefix["segments"]:
            for _ in range(int(n)):
                env.step(int(b) & 0xFF)
    if frame >= len(actions):
        return (frame, hex(bits), k, False, -1, 0)
    lives0 = int(env.ram_values([profile.lives_addr])[0])
    for t in range(frame):
        env.step(actions[t])
    for _ in range(k):
        env.step(bits)
    max_wx = 0
    for t in range(frame + k, len(actions)):
        env.step(actions[t])
        rv = [int(v) for v in env.ram_values(
            [profile.player_x_addr, profile.scroll_x_addr,
             profile.scroll_page_addr, profile.lives_addr,
             profile.level_addr, profile.level_addr + 1])]
        wx = rv[0] + rv[1] + 256 * rv[2]
        max_wx = max(max_wx, wx)
        if int(rv[3]) < lives0:
            return (frame, hex(bits), k, False, t + 1, max_wx)
        marker = ((rv[4] & 0xFF) << 4) | (rv[5] & 0x0F)
        if marker == target_level:
            return (frame, hex(bits), k, True, t + 1, max_wx)
    return (frame, hex(bits), k, False, -1, max_wx)


def main(argv=None) -> int:
    args = _parse(argv)
    try:
        profile = load_profile(args.game)
        spec = load_level_entry(args.game, args.level)
        route = load_route(args.route)
        cases = _load_cases(args.suite)
        prefix = load_route(args.prefix) if args.prefix else None
    except Exception as exc:  # noqa: BLE001
        print(f"audit: {exc}", file=sys.stderr)
        return 2
    rom = os.path.expanduser(args.rom or profile.rom)
    if not Path(rom).is_file():
        print(f"audit: ROM 不存在：{rom}", file=sys.stderr)
        return 2
    try:
        from nes_py.nes_env import NESEnv
    except ImportError as exc:
        print(f"audit: 需要 nes-py（.venv314）：{exc}", file=sys.stderr)
        return 2

    actions = _flatten(route)
    target = int(spec["target_level"])
    env = NESEnv(rom, render_mode="rgb_array")
    results = []
    try:
        for case in cases:
            r = _run_case(env, profile, actions, prefix, case, target)
            print(r, flush=True)
            results.append(r)
    finally:
        env.close()

    ok = sum(1 for r in results if r[3])
    lo, hi = _wilson(ok, len(results))
    print(f"SUMMARY old-label valid {ok}/{len(results)} "
          f"wilson95=[{lo:.3f},{hi:.3f}]", flush=True)
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
