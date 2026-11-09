#!/usr/bin/env python3
"""纯视觉策略离线闭环评测：不经内核/窗口，直接用 nes-py 跑学生。

    PYTHONPATH=src .venv314/bin/python scripts/eval_vision_policy.py \\
        --model models/fc_smb_vision_policy_v2_cw.npz --workers 4

每个 case 从 boot 开始；学生只拿到连续画面和实际动作历史，RAM 只用于在
评测侧报告清关/掉命/进度，不进入策略输入。可选 `--suite/--seed` 在学生
rollout 中注入固定扰动，用来衡量“被打断后还能不能自己接回来”。

退出码：0 = 所有 case 清关；1 = 有失败；2 = 参数/模型/ROM/数据错误。

和 ``play_vision.py`` 的分工：这里是训练期快速迭代（无实时节拍、可并行），
最终部署验收仍以 60 Hz 内核的 ``play_vision.py --strict`` 为准。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from multiprocessing import get_context
from pathlib import Path
from typing import Any

# BLAS 线程必须在 numpy 导入前限制；默认 1 线程，显式环境变量优先。
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.config import load_profile                     # noqa: E402
from fca.decide.local_model import LocalPolicy, LocalPolicyError  # noqa: E402
from fca.live import level_marker, life_dropped, world_x  # noqa: E402
from fca.route import level_marker_matches               # noqa: E402
from fca.vision import build_feature, to_gray            # noqa: E402

PROFILE: Any = None
POLICY: Any = None
MAX_FRAMES = 4000

# 与 eval_local_policy.py 保持同一套排错动作：停、左、左+B、右、A+右、右+B、A+右+B。
PERTURB_ACTIONS = (0x00, 0x40, 0x42, 0x80, 0x81, 0x82, 0x83)
PERTURB_LENGTHS = (1, 2, 3, 6, 12)


def _parse(argv):
    ap = argparse.ArgumentParser(prog="eval_vision_policy.py")
    ap.add_argument("--model", default="models/fc_smb_vision_policy_v2_cw.npz")
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--frames", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=None,
                    help="生成固定种子的扰动 case；与 --suite 互斥")
    ap.add_argument("--count", type=int, default=16)
    ap.add_argument("--suite", default=None,
                    help="固定扰动清单 JSON：[{frame,frames,bits}, ...]")
    ap.add_argument("--quick", action="store_true",
                    help="无扰动基线（默认就是无扰动；保留给旧命令行）")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--rom", default=None)
    return ap.parse_args(argv)


def _random_cases(seed: int, count: int):
    rng = np.random.default_rng(int(seed))
    seen: set[tuple[int, int, int]] = set()
    out: list[tuple[int, int, int]] = []
    limit = max(1, int(count))
    tries = 0
    while len(out) < limit and tries < limit * 50:
        tries += 1
        pf = int(rng.integers(30, 1900))
        bits = int(PERTURB_ACTIONS[int(rng.integers(0, len(PERTURB_ACTIONS)))])
        k = int(PERTURB_LENGTHS[int(rng.integers(0, len(PERTURB_LENGTHS)))])
        key = (pf, k, bits)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    out.sort()
    return out


def _load_suite(path: str):
    data = json.loads(Path(path).expanduser().read_text())
    if not isinstance(data, list) or not data:
        raise ValueError("suite 必须是非空数组")
    out = []
    for item in data:
        pf, k, bits = (item["frame"], item["frames"], item["bits"]) \
            if isinstance(item, dict) else item
        bits = int(bits, 0) if isinstance(bits, str) else int(bits)
        out.append((int(pf), int(k), bits & 0xFF))
    return out


def _wilson(ok: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = ok / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _boot_obs(env, boot):
    """按 BootStep 走到 gameplay 并返回该帧画面（不额外多走 0 输入帧）。"""
    obs = None
    for step in boot:
        for _ in range(int(getattr(step, "wait", 0))):
            obs, *_ = env.step(0)
        bits = int(getattr(step, "bits", 0)) & 0xFF
        for _ in range(int(getattr(step, "frames", 0))):
            obs, *_ = env.step(bits)
    return obs


def _run_one(case):
    """case = (perturb_frame, perturb_frames, bits)；pf<0 表示纯基线。"""
    pf, k, bits = case
    from nes_py.nes_env import NESEnv

    env = NESEnv(os.path.expanduser(PROFILE.rom), render_mode="rgb_array")
    try:
        env.reset()
        obs = _boot_obs(env, PROFILE.boot)

        stack = int(POLICY.stack)
        frame_hw = tuple(POLICY.frame_hw)
        buf: list[np.ndarray] = []
        hist: list[int] = []
        lives0 = (int(env.ram_values([PROFILE.lives_addr])[0])
                  if PROFILE.lives_addr >= 0 else -1)
        prev_lives = lives0
        start_marker = level_marker(np.asarray(env.ram_values(range(0x0800)),
                                               dtype=np.uint8), PROFILE)
        max_x = 0
        end_x = 0
        death = False
        clear_frame = -1
        for frame in range(MAX_FRAMES):
            g = to_gray(obs, frame_hw)
            buf.append(g)
            if len(buf) > stack:
                del buf[0]
            while len(buf) < stack:
                buf.insert(0, g)
            last = int(hist[-1]) if hist else 0
            feat = build_feature(buf, last, POLICY.classes, stack,
                                 with_action=POLICY.uses_action_history)
            act = int(POLICY.predict(feat))
            if 0 <= pf <= frame < pf + k:
                act = int(bits)
            hist.append(act)
            obs, *_ = env.step(act)

            ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
            end_x = world_x(ram, PROFILE)
            max_x = max(max_x, end_x)
            lives = int(ram[PROFILE.lives_addr]) if PROFILE.lives_addr >= 0 else -1
            if life_dropped(prev_lives, lives):
                death = True
                break
            if lives >= 0:
                prev_lives = lives
            marker = level_marker(ram, PROFILE)
            if PROFILE.target_level >= 0 and level_marker_matches(
                    marker, PROFILE.target_level, start_marker):
                clear_frame = frame + 1
                break
        return {
            "perturb": [int(pf), int(k), hex(int(bits) & 0xFF)] if pf >= 0 else None,
            "clear": clear_frame > 0,
            "clear_frame": int(clear_frame),
            "death": bool(death),
            "max_x": int(max_x),
            "end_x": int(end_x),
            "lives_start": int(lives0),
        }
    finally:
        env.close()


def main(argv=None) -> int:
    global PROFILE, POLICY, MAX_FRAMES
    args = _parse(argv)
    try:
        PROFILE = load_profile(args.game)
    except (KeyError, OSError) as exc:
        print(f"eval-vision: {exc}", file=sys.stderr)
        return 2
    try:
        POLICY = LocalPolicy(os.path.expanduser(args.model))
    except LocalPolicyError as exc:
        print(f"eval-vision: {exc}", file=sys.stderr)
        return 2
    if not POLICY.visual:
        print(f"eval-vision: {args.model} 不是视觉模型（无 frame_hw/stack）",
              file=sys.stderr)
        return 2
    if args.rom:
        PROFILE.rom = args.rom
    if not Path(os.path.expanduser(PROFILE.rom)).is_file():
        print(f"eval-vision: ROM 不存在：{PROFILE.rom}", file=sys.stderr)
        return 2
    MAX_FRAMES = int(args.frames)

    if args.suite and args.seed is not None:
        print("eval-vision: --suite 与 --seed 只能二选一", file=sys.stderr)
        return 2
    try:
        if args.suite:
            cases = _load_suite(args.suite)
            origin = f"suite={args.suite}"
        elif args.seed is not None:
            cases = _random_cases(int(args.seed), int(args.count))
            origin = f"seed={args.seed} count={len(cases)}"
        else:
            cases = [(-1, 0, 0)]
            origin = "baseline"
    except (OSError, ValueError, KeyError) as exc:
        print(f"eval-vision: case 清单读取失败：{exc}", file=sys.stderr)
        return 2

    print(f"eval-vision: model={POLICY.path} cases={len(cases)} "
          f"workers={args.workers} origin={origin}", file=sys.stderr)
    results = []
    with get_context("fork").Pool(min(int(args.workers), len(cases))) as pool:
        for r in pool.imap_unordered(_run_one, cases):
            print(json.dumps(r, ensure_ascii=False, separators=(",", ":")),
                  flush=True)
            results.append(r)
    ok = sum(1 for r in results if r["clear"])
    lo, hi = _wilson(ok, len(cases))
    deaths = sum(1 for r in results if r["death"])
    best = max((r["max_x"] for r in results), default=0)
    print(f"SUMMARY clear={ok}/{len(cases)} death={deaths} "
          f"best_max_x={best} wilson95=[{lo:.3f},{hi:.3f}]", flush=True)
    if args.json_out:
        p = Path(args.json_out).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            "model": str(POLICY.path), "origin": origin,
            "frames_limit": MAX_FRAMES, "results": results,
        }, ensure_ascii=False, indent=2) + "\n")
    return 0 if ok == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
