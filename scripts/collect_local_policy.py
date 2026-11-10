#!/usr/bin/env python3
"""采集本地策略的行为克隆数据：把 route 的逐帧 RAM 与按键写成 ``.npz``。

    PYTHONPATH=src .venv314/bin/python scripts/collect_local_policy.py \\
        --route data/routes/supermario_1-1.json \\
        --out data/local_policy/smb_1-1_expert.npz

输出字段：
  X      (N, 2048) uint8   动作执行前的完整 NES RAM（$0000-$07FF）
  y      (N,)      uint8   这一帧的按键位
  diag   (N, 7)    int16   [$03AD,$03B8,$071C,$071A,$075A,$075F,$0760]

训练脚本用 ``.venv``（sklearn），采集/推理用 ``.venv314``（nes-py + numpy）。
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

from fca.config import load_profile          # noqa: E402
from fca.replay import apply_boot, boot_frames  # noqa: E402
from fca.route import RouteError, load_level_entry, load_route  # noqa: E402

DIAG_ADDRS = [0x03AD, 0x03B8, 0x071C, 0x071A, 0x075A, 0x075F, 0x0760]


def _parse(argv):
    ap = argparse.ArgumentParser(prog="collect_local_policy.py")
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--route", default="data/routes/supermario_1-1.json")
    ap.add_argument("--out", default="data/local_policy/smb_1-1_expert.npz")
    ap.add_argument("--prefix", default=None,
                    help="先回放的前置 route（例如 1-1 到 1-2）")
    ap.add_argument("--use-route-prefix", action="store_true",
                    help="回放 --route 自带的 prefix_segments，并用它自带的 "
                         "start_marker/start_x/start_y（链式 tas_chain 产物的标准用法）")
    ap.add_argument("--start-marker", type=int, default=-1,
                    help="等关卡号到该值再开始采集")
    ap.add_argument("--start-x", type=int, default=None)
    ap.add_argument("--start-y", type=int, default=None)
    ap.add_argument("--max-wait", type=int, default=1800)
    ap.add_argument("--boot-model", default=None,
                    help="用本地模型完成 boot（所有启动按键来自模型）")
    ap.add_argument("--intro-frames", type=int, default=180,
                    help="模型首次 Start 后到可操作的固定过场帧数")
    ap.add_argument("--max-boot", type=int, default=300)
    ap.add_argument("--switch-offset", type=int, default=0,
                    help="模型 boot 后额外零输入帧，用于覆盖实时切换抖动")
    ap.add_argument("--rom", default=None, help="覆盖 ROM 路径（排查用）")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = _parse(argv)
    try:
        profile = load_profile(args.game)
        route = json.loads(Path(args.route).read_text())
        if "segments" not in route:
            raise RouteError(f"{args.route} 缺 segments")
        level_id = str(route.get("level", "1-1"))
        try:
            spec = load_level_entry(args.game, level_id)
        except (KeyError, OSError) as exc:
            if not args.use_route_prefix:
                raise
            # 新关卡还没写进 games 配置时，route 自带 prefix/起点，足以采集；
            # 这里显式降级成空 spec，避免“先生成 route 再同步配置”的顺序陷阱。
            print(f"collect: {level_id} 不在 games 配置里，按 route 自带字段采集"
                  f"（{exc}）", file=sys.stderr)
            spec = {}
        if args.use_route_prefix:
            prefix = {"segments": route.get("prefix_segments") or []}
            if args.start_marker >= 0:
                start_marker = args.start_marker
            else:
                start_marker = int(route.get("start_marker", -1))
            start_x = args.start_x if args.start_x is not None else route.get("start_x")
            start_y = args.start_y if args.start_y is not None else route.get("start_y")
            prefix_path = None
        else:
            prefix_path = (args.prefix if args.prefix is not None
                           else spec.get("prefix"))
            start_marker = (args.start_marker if args.start_marker >= 0
                            else int(spec.get("start_marker", -1)))
            start_x = args.start_x if args.start_x is not None else spec.get("start_x")
            start_y = args.start_y if args.start_y is not None else spec.get("start_y")
            prefix = (json.loads(Path(prefix_path).read_text())
                      if prefix_path else None)
            if prefix is not None and "segments" not in prefix:
                raise RouteError(f"{prefix_path} 缺 segments")
        if (not args.use_route_prefix and prefix is not None
                and int(prefix.get("boot_frames", -1)) != boot_frames(profile.boot)):
            raise RouteError(
                f"prefix boot_frames={prefix.get('boot_frames')} != {boot_frames(profile.boot)}")
    except (KeyError, OSError, ValueError, RouteError, json.JSONDecodeError) as exc:
        print(f"collect: {exc}", file=sys.stderr)
        return 2
    rom = os.path.expanduser(args.rom or profile.rom)
    if not Path(rom).is_file():
        print(f"collect: ROM 不存在：{rom}", file=sys.stderr)
        return 2

    try:
        from nes_py.nes_env import NESEnv
    except ImportError as exc:
        print(f"collect: 需要 nes-py（用 .venv314/bin/python）：{exc}", file=sys.stderr)
        return 2

    env = NESEnv(rom, render_mode="rgb_array")
    try:
        env.reset()
        if args.boot_model:
            from fca.decide.local_model import LocalPolicy
            boot_policy = LocalPolicy(args.boot_model)
            start_at = -1
            f = 0
            while f < int(args.max_boot):
                ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
                bits = boot_policy.predict(ram)
                if bits and start_at < 0:
                    start_at = f
                env.step(bits)
                f += 1
                if start_at >= 0 and f >= start_at + int(args.intro_frames):
                    break
            if start_at < 0:
                print("collect: boot 模型没有给出 Start", file=sys.stderr)
                return 2
            rv = [int(v) for v in env.ram_values(DIAG_ADDRS)]
            print(f"collect: model boot start_at={start_at} switch_f={f} "
                  f"x={rv[0]} y={rv[1]} marker={((rv[5] & 0xFF) << 4) | (rv[6] & 0x0F)}",
                  file=sys.stderr, flush=True)
        else:
            apply_boot(env, profile.boot)
        for _ in range(max(0, int(args.switch_offset))):
            env.step(0)
        if prefix is not None:
            for bits, count in prefix["segments"]:
                for _ in range(int(count)):
                    env.step(int(bits) & 0xFF)
        if start_marker >= 0:
            ok = False
            for _ in range(max(1, int(args.max_wait))):
                rv = [int(v) for v in env.ram_values(DIAG_ADDRS)]
                marker = ((rv[5] & 0xFF) << 4) | (rv[6] & 0x0F)
                if (marker == start_marker
                        and (start_x is None or rv[0] == start_x)
                        and (start_y is None or rv[1] == start_y)):
                    ok = True
                    break
                env.step(0)
            if not ok:
                print(f"collect: 等待 start_marker={start_marker} 超时",
                      file=sys.stderr)
                return 2
        xs: list[np.ndarray] = []
        ys: list[int] = []
        prevs: list[int] = []
        diag: list[list[int]] = []
        prev_bits = 0
        for bits, count in route["segments"]:
            for _ in range(int(count)):
                ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
                xs.append(ram.copy())
                ys.append(int(bits) & 0xFF)
                prevs.append(int(prev_bits) & 0xFF)
                diag.append([int(v) for v in env.ram_values(DIAG_ADDRS)])
                env.step(int(bits) & 0xFF)
                prev_bits = int(bits) & 0xFF
    finally:
        env.close()

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    x = np.stack(xs)
    y = np.asarray(ys, dtype=np.uint8)
    d = np.asarray(diag, dtype=np.int16)
    prev_action = np.asarray(prevs, dtype=np.uint8)
    np.savez_compressed(out, X=x, y=y, diag=d, prev_action=prev_action)
    uniq, counts = np.unique(y, return_counts=True)
    print(f"saved {out} X={x.shape} y={y.shape} "
          f"classes={dict(zip((int(u) for u in uniq), (int(c) for c in counts)))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
