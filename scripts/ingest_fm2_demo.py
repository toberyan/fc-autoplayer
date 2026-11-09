#!/usr/bin/env python3
"""把人工示范（FCEUX FM2 输入记录）转成纯视觉训练数据。

    PYTHONPATH=src .venv314/bin/python scripts/ingest_fm2_demo.py \\
        --fm2 ~/demos/smb_1-3.fm2 --out data/local_policy/smb_1-3_demo.npz

录的是“人实际按了什么”，导出的是同口径的 ``F/y``：
每一帧先截最终画面，再发这一帧的按键。训练和部署都只使用画面与按键，
不读内存；这里的 RAM 只用于在导入报告里说明清关/掉命/进度，不进入数据。

FM2 必须与 ``configs/games.toml`` 指向的同一 ROM 录制。FCEUX 的 lag 帧
不会在 nes-py 里自动跳过；导入报告会给出是否清关/掉命，用于判断是否同步。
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

from fca.config import load_profile                 # noqa: E402
from fca.fm2 import parse_fm2                       # noqa: E402
from fca.live import level_marker, life_dropped, world_x  # noqa: E402
from fca.route import level_marker_matches          # noqa: E402
from fca.teacher import DIAG_ADDRS                  # noqa: E402
from fca.vision import PREPROCESS_VERSION, to_gray  # noqa: E402


def _parse(argv):
    ap = argparse.ArgumentParser(prog="ingest_fm2_demo.py")
    ap.add_argument("--fm2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--frame-hw", nargs=2, type=int, default=[60, 64])
    ap.add_argument("--skip-frames", type=int, default=0,
                    help="丢弃电影开头若干帧（例如只保留进入关卡后的部分）")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--boot", action="store_true",
                    help="先按配置的 boot 序列进入 gameplay（电影本身不含启动时用）")
    ap.add_argument("--rom", default=None)
    return ap.parse_args(argv)


def _boot_steps(env, boot):
    for step in boot:
        for _ in range(int(getattr(step, "wait", 0))):
            env.step(0)
        bits = int(getattr(step, "bits", 0)) & 0xFF
        for _ in range(int(getattr(step, "frames", 0))):
            env.step(bits)


def main(argv=None) -> int:
    args = _parse(argv)
    try:
        profile = load_profile(args.game)
    except (KeyError, OSError) as exc:
        print(f"ingest-fm2: {exc}", file=sys.stderr)
        return 2
    fm2 = Path(args.fm2).expanduser()
    if not fm2.is_file():
        print(f"ingest-fm2: FM2 不存在：{fm2}", file=sys.stderr)
        return 2
    rom = os.path.expanduser(args.rom or profile.rom)
    if not Path(rom).is_file():
        print(f"ingest-fm2: ROM 不存在：{rom}", file=sys.stderr)
        return 2
    try:
        from nes_py.nes_env import NESEnv
    except ImportError as exc:
        print(f"ingest-fm2: 需要 nes-py（.venv314）：{exc}", file=sys.stderr)
        return 2

    actions = parse_fm2(fm2)
    if not actions:
        print("ingest-fm2: FM2 里没有输入帧", file=sys.stderr)
        return 2
    start = max(0, int(args.skip_frames))
    stop = len(actions) if args.max_frames <= 0 else min(
        len(actions), start + int(args.max_frames))
    if start >= stop:
        print(f"ingest-fm2: 区间为空 start={start} stop={stop}", file=sys.stderr)
        return 2

    frame_hw = (int(args.frame_hw[0]), int(args.frame_hw[1]))
    env = NESEnv(rom, render_mode="rgb_array")
    frames: list[np.ndarray] = []
    labels: list[int] = []
    diag: list[list[int]] = []
    frame_ids: list[int] = []
    try:
        env.reset()
        if args.boot:
            _boot_steps(env, profile.boot)
        # 先把电影开头丢弃的帧按真实输入走掉，保证状态一致。
        for bits in actions[:start]:
            env.step(int(bits) & 0xFF)
        obs = env.render()
        start_marker = level_marker(
            np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8), profile)
        lives0 = (int(env.ram_values([profile.lives_addr])[0])
                  if profile.lives_addr >= 0 else -1)
        prev_lives = lives0
        death_frame = None
        clear_frame = None
        max_x = 0
        for i in range(start, stop):
            bits = int(actions[i]) & 0xFF
            ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
            frames.append(to_gray(obs, frame_hw))
            labels.append(bits)
            diag.append([int(v) for v in
                         env.ram_values(DIAG_ADDRS)])
            frame_ids.append(i)
            max_x = max(max_x, world_x(ram, profile))
            obs, *_ = env.step(bits)
            post = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
            if (profile.target_level >= 0
                    and level_marker_matches(level_marker(post, profile),
                                             profile.target_level, start_marker)):
                clear_frame = i
                break
            lives = (int(env.ram_values([profile.lives_addr])[0])
                     if profile.lives_addr >= 0 else -1)
            if life_dropped(prev_lives, lives):
                death_frame = i
                break
            if lives >= 0:
                prev_lives = lives
    finally:
        env.close()

    F = np.stack(frames).astype(np.uint8)
    y = np.asarray(labels, dtype=np.uint8)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, F=F, y=y, diag=np.asarray(diag, dtype=np.int16),
        frame_ids=np.asarray(frame_ids, dtype=np.int32),
        frame_hw=np.asarray(F.shape[1:], dtype=np.int32),
        preprocess=np.asarray(PREPROCESS_VERSION),
        source=np.asarray(str(fm2)),
    )
    report = {
        "fm2": str(fm2), "out": str(out), "frames": int(len(F)),
        "frame_range": [start, start + len(F)],
        "level_clear": clear_frame is not None,
        "clear_frame": int(clear_frame) if clear_frame is not None else -1,
        "death_frame": int(death_frame) if death_frame is not None else -1,
        "lives_start": int(lives0), "max_x": int(max_x),
        "frame_hw": list(F.shape[1:]),
    }
    print(json.dumps(report, ensure_ascii=False, separators=(",", ":")))
    return 0 if death_frame is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
